//! A long piece's Q8_0 products of few rows on AMD's matrix units (the mixers' down products, 260 rows of 8,192), each
//! subgroup by itself. The arithmetic is `super::product`'s, the same operations in the same order for every output, so
//! every output has the same bits; what differs from the kernels of `placed` is how the work is laid out:
//!
//! - **No subgroup waits for another.** A subgroup takes 16 positions by a few tiles of 16 rows. On AMD's units a thread of
//!   a subgroup of 64 holds 16 bytes of an int8 matrix of 16 x 16: thread l row l % 16 of the weights', column l % 16 of the
//!   limbs' (`probe`). A row's 16 codes lie side by side in VRAM as Q8_0 has them, so the units load the weights from there
//!   and nothing is staged. The limbs are made by the four threads of a position and go to the four that hold its column
//!   through workgroup memory that no other subgroup touches.
//! - **A position's limbs serve 64 or 48 rows of one subgroup**, where the placed kernels' serve the 64 of two that wait for each
//!   other at every block.
//! - **Two subgroups a workgroup**, each with positions of its own: a workgroup's subgroups go to the two SIMDs of one compute
//!   unit, so that no SIMD has more of them than another. The rows' tiles are shared as evenly as they go (17 tiles as 4, 4,
//!   3, 3 and 3), and a tile of positions' workgroups start one after another, the larger share at another place each time.
//!   So the positions' numbers, 67 MB for a piece of 2,048, come from VRAM once and from the card's caches after that.
//! - **What a block needs is asked for a block ahead**, in blocks of the kernel's own (`product`'s `apart`): the driver's compiler
//!   moves a load down to its first use within a block (without them a mixer took 1.49 ms for 1.46).
//! - **A limb's sum is begun at the bits of 1.5 2^23**, so that the int32 is, as an f32, 1.5 2^23 + the sum exactly: a
//!   subtraction for a conversion, and a fused multiply-add for the shift by 2^8.
//!
//! That a long piece's down product read its input once for all the rows is the idea of AMD's Loom project, from its notes on
//! Qwen3.8-Flash-Next's mixers (github.com/loom-fun/loom-skills, MIT); its kernels are others and take 16-bit floats.
//! Measured on an RX 7900 GRE (`kbench mma held`; results/reading.md, "The mixers' down products").

use super::{floats, op, Codes, Spv};

/// How a product is cut: the most tiles of 16 rows a subgroup takes, and the subgroups of a workgroup, 16 positions each.
/// Written "4x2".
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Form {
    pub tiles: u32,
    pub waves: u32,
}

/// The form of a product of `rows` rows: KEYHOLE_MMA_HELD's where it names one, else two subgroups a workgroup and the rows in
/// five shares, the fastest for Qwen4-35B-A3B's 260 rows and Flash-Next's 324 on an RX 7900 GRE (4x2 and 5x2): its 80
/// compute units then take two workgroups each for 1,024 positions, and four for 2,048.
pub fn form_for(rows: usize) -> Form {
    std::env::var("KEYHOLE_MMA_HELD").ok().and_then(|v| v.parse().ok()).unwrap_or(Form { tiles: rows.div_ceil(16).div_ceil(5) as u32, waves: 2 })
}

/// The forms the tune's search tries for a product beside `form_for`'s (search/placed.rs).
pub const FORMS: [Form; 5] = [Form { tiles: 2, waves: 2 }, Form { tiles: 3, waves: 2 }, Form { tiles: 4, waves: 2 }, Form { tiles: 5, waves: 2 }, Form { tiles: 4, waves: 4 }];

impl std::str::FromStr for Form {
    type Err = String;
    fn from_str(v: &str) -> Result<Form, String> {
        let n: Vec<u32> = v.split('x').filter_map(|n| n.parse().ok()).collect();
        match n[..] {
            [tiles, waves] if (1..=8).contains(&tiles) && [1, 2, 4, 8].contains(&waves) => Ok(Form { tiles, waves }),
            _ => Err(format!("{v}: a form is TILESxSUBGROUPS, up to 8 tiles of 16 rows a subgroup and 1, 2, 4 or 8 subgroups, as 4x2")),
        }
    }
}

impl std::fmt::Display for Form {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}x{}", self.tiles, self.waves)
    }
}

/// Positions of a run that a kernel takes alone, the first of them and how many at most (`TURN`): a run in turns.
pub type Turn = (usize, usize);

/// The positions of one turn of a long piece through a mixer's first two kernels (qwen4/open.rs `in_turns`).
pub const TURN: usize = 1024;

/// Pieces of more positions than this go in turns, where a position's normed streams take `bytes`: those whose streams take
/// more than 60 MB. The RX 7900 GRE's last cache holds 64 MB; the two kernels took it 1.319 ms for 1.346 in turns at 1,792
/// positions of 32 KB, 1.451 for 1.410 at 1,920 and 1.780 for 1.465 at 2,048 (`kbench mma mixer`, with the kernels after them).
pub fn turns_past(bytes: usize) -> usize {
    60_000_000 / bytes
}

/// Whether a card of `vendor` and PCI `device` whose threads hold what these kernels are written for (`holds`) takes them
/// where no tune says: RDNA3's cards, unless KEYHOLE_MMA_PLACED names the placed kernels' shape for every product. With
/// KEYHOLE_MMA_HELD=0 none does (the placed kernels, as before: to compare); with 1, or a form for every such product
/// ("4x2"), any AMD card.
pub fn wanted(vendor: u32, device: u32) -> bool {
    match std::env::var("KEYHOLE_MMA_HELD").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        Some(v) => v.parse::<Form>().map(|_| true).unwrap_or_else(|e| panic!("KEYHOLE_MMA_HELD: {e}")),
        None => floats::of_rdna3(vendor, device) && std::env::var_os("KEYHOLE_MMA_PLACED").is_none(),
    }
}

/// Whether there is such a kernel for a product of `rows` rows of `cols` weights in `codes`: Q8_0's of fewer than 512 rows, of
/// an even number of blocks (a word holds two blocks' scales). The units load whole tiles of rows: those past the last
/// row must lie inside the matrix's own buffer, where its scales are.
pub fn serves(codes: Codes, rows: usize, cols: usize) -> bool {
    codes == Codes::Q8 && rows < 512 && cols.is_multiple_of(64) && (rows.next_multiple_of(16) - rows) * 16 <= rows
}

/// A product's kernel as a load takes it (`super::long_in`), or for `turn` its positions alone.
pub fn kernel(form: Form, rows: usize, cols: usize, row: usize, at: usize, turn: Option<Turn>) -> floats::Kernel {
    let turn = turn.map_or(String::new(), |(from, most)| format!(" {from} {most}"));
    ((format!("mma held {rows} {} {row} {at} {form}{turn}", cols / 32), vec![]), grid(rows, form))
}

/// The words of a `kernel`'s marker after "mma held ".
pub(super) fn from_marker(rest: &str) -> Option<Vec<u32>> {
    let v: Vec<&str> = rest.split(' ').collect();
    let n = |i: usize| v.get(i).and_then(|t| t.parse::<usize>().ok());
    Some(product(n(0)? as u32, n(1)? as u32, v.get(4)?.parse().ok()?, n(2)? as u32, n(3)? as u32, n(5).zip(n(6))))
}

/// The threads of a workgroup, and its workgroup memory in bytes.
pub fn takes(form: Form) -> (u32, u32) {
    (64 * form.waves, form.waves * (128 * 16 + 16 * 4))
}

/// The shares the rows are cut into: each `form.tiles` tiles of 16 rows, or one fewer.
fn shares(rows: u32, form: Form) -> u32 {
    rows.div_ceil(16).div_ceil(form.tiles)
}

/// The positions a workgroup takes, then the workgroups in y and z.
pub fn grid(rows: usize, form: Form) -> [u32; 3] {
    [16 * form.waves, shares(rows as u32, form), 1]
}

/// The u32s `probe` writes a thread: for a matrix of use A and one of use B its length and 16 components.
const PROBED: usize = 34;

/// Which components of int8 matrices a thread holds: thread t's words at PROBED t of the u32s at binding 0 are the length
/// of a matrix for use A and its first 16 components, as many as there are (component (r, k) being 16 r + k), then the
/// same of one for use B (component (k, c) being 16 c + k).
fn probe() -> Vec<u32> {
    let mut s = Spv::new([64, 1, 1], &[op::INT8, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let u = s.u32t();
    let u8t = s.ty(op::TYPE_INT, &[8, 0]);
    let out = s.storage(0, u, 4);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let table = s.shared(u8t, 256);
    for part in 0..4 {
        let off = s.cu(64 * part);
        let e = s.iadd(lane, off);
        let b = s.op(op::U_CONVERT, u8t, &[e]);
        let p = s.at(op::WORKGROUP, u8t, table, e);
        s.store(p, b);
    }
    s.barrier();
    let (c0, c17, each, c16) = (s.cu(0), s.cu(17), s.cu(PROBED as u32), s.cu(16));
    let base = s.imul(lane, each);
    for (mat, layout, at) in [(op::USE_A, op::ROW_MAJOR, c0), (op::USE_B, op::COLUMN_MAJOR, c17)] {
        let ty = s.mat(u8t, mat);
        let p = s.at(op::WORKGROUP, u8t, table, c0);
        let m = s.mload(ty, p, layout, c16);
        let at = s.iadd(base, at);
        let len = s.op(op::COOPERATIVE_MATRIX_LENGTH, u, &[ty]);
        let po = s.at(op::STORAGE_BUFFER, u, out, at);
        s.store(po, len);
        let held = s.local(ty);
        s.store(held, m);
        let (some, one) = (s.umin(len, c16), s.cu(1));
        let first = s.iadd(at, one);
        s.range(c0, some, one, |s, e| {
            let p = s.at(op::FUNCTION_CLASS, u8t, held, e);
            let v = s.load(u8t, p);
            let v = s.op(op::U_CONVERT, u, &[v]);
            let k = s.iadd(first, e);
            let po = s.at(op::STORAGE_BUFFER, u, out, k);
            s.store(po, v);
        });
    }
    s.finish()
}

static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Whether this process's device holds the matrices as these kernels are written for (`as_written`), asked of it once: by a
/// load on a card that takes the kernels unasked or whose tune names one, and by the tune's search. Only where the placed
/// kernels' places of the sums are as written too (`super::Way::placed`).
pub fn holds(gpu: &crate::gpu::Gpu) -> bool {
    *HOLDS.get_or_init(|| as_written(gpu))
}

/// Whether `holds` has been asked and was true.
pub fn known() -> bool {
    HOLDS.get() == Some(&true)
}

/// Whether the device's threads hold the components these kernels are written for (`probe`).
pub fn as_written(gpu: &crate::gpu::Gpu) -> bool {
    let kernel = gpu.spirv_kernel(&probe(), &[false]);
    let words = 64 * PROBED;
    let out = gpu.storage(words as u64 * 4);
    let bind = gpu.bind(&kernel, &[&out]);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    crate::gpu::run(&mut encoder.begin_compute_pass(&Default::default()), &kernel, &bind, (1, 1));
    let mut got = vec![0f32; words];
    gpu.finish(encoder, &out, &gpu.staging(words as u64 * 4), &mut got);
    (0..64).all(|t| [0, 17].iter().all(|at| got[PROBED * t + at].to_bits() == 16 && (0..16).all(|e| got[PROBED * t + at + 1 + e].to_bits() as usize == 16 * (t % 16) + e)))
}

/// The product y = W x of a run's positions over `rows` rows of `blocks` blocks of 32 weights in Q8_0, on the bindings and
/// with the outputs of `super::placed::product`; with `turn`, of those positions of the run alone, each output in its
/// place all the same.
pub fn product(rows: u32, blocks: u32, form: Form, row: u32, at: u32, turn: Option<Turn>) -> Vec<u32> {
    assert!(serves(Codes::Q8, rows as usize, blocks as usize * 32), "{rows} rows of {blocks} blocks: no such kernel");
    let tiles = rows.div_ceil(16);
    let shares = shares(rows, form);
    let (least, uneven) = (tiles / shares, !tiles.is_multiple_of(shares));
    let most = tiles.div_ceil(shares) as usize;
    let mut s = Spv::new([64 * form.waves, 1, 1], &[op::FLOAT16, op::INT8, op::GROUP_NON_UNIFORM, op::GROUP_NON_UNIFORM_ARITHMETIC, op::GROUP_NON_UNIFORM_CLUSTERED, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h) = (s.u32t(), s.i32t(), s.f32t(), s.f16t());
    let (i8t, u8t) = (s.i8t(), s.ty(op::TYPE_INT, &[8, 0]));
    let b4 = s.ty(op::TYPE_VECTOR, &[u8t, 4]);
    let v4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let pp = s.uniform4(0);
    let w = s.storage(1, u, 4);
    let w16 = s.storage(1, u4, 16); // the same buffer, 16 bytes at a time
    let x = s.storage(2, v4, 16);
    let y = s.storage(3, f, 4);
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let size = s.builtin(u3, op::NUM_WORKGROUPS);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    // A block's limbs, each subgroup's 128 vec4: 16 bytes of limb j of position p's numbers 16 k on, at 16 (2 j + k) + p;
    // and the positions' 2^-S.
    let limbs = s.shared(u4, 128 * form.waves);
    let downs = s.shared(f, 16 * form.waves);
    let (ma, mbu, mbi, mc) = (s.mat(i8t, op::USE_A), s.mat(u8t, op::USE_B), s.mat(i8t, op::USE_B), s.mat(i, op::USE_ACC));
    let begin = s.ci(0x4b40_0000); // 1.5 2^23 as an f32
    let begin = s.fill(mc, begin);
    let zero_f = s.cf(0.0);
    let nan = s.cf(f32::NAN);
    let (c0, c1, c2, c4, c8, c16) = (s.cu(0), s.cu(1), s.cu(2), s.cu(4), s.cu(8), s.cu(16));
    // The workgroups in the order the device starts them: a tile of positions' every share of the rows, then the next
    // positions'. Which share comes first turns from one tile to the next: a compute unit that takes every n-th workgroup
    // gets shares of either size.
    let shares_c = s.cu(shares);
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let gy = s.op(op::COMPOSITE_EXTRACT, u, &[group, 1]);
    let width = s.op(op::COMPOSITE_EXTRACT, u, &[size, 0]);
    let l = s.imul(gy, width);
    let l = s.iadd(l, gx);
    let of = s.udiv(l, shares_c);
    let within = s.umod(l, shares_c);
    let turned = s.iadd(within, of);
    let share = s.umod(turned, shares_c);
    // The run's positions, or the turn's: how many there are, counted from the first of them.
    let run = s.field(pp, 1);
    let start = s.cu(turn.map_or(0, |t| t.0 as u32));
    let count = match turn {
        None => run,
        Some((_, most)) => {
            let from = s.umin(run, start);
            let left = s.op(op::I_SUB, u, &[run, from]);
            let most = s.cu(most as u32);
            s.umin(left, most)
        }
    };
    let waves_c = s.cu(form.waves);
    let first = s.imul(of, waves_c);
    let first_wave = s.imul(first, c16);
    let live = s.ult(first_wave, count);
    let tot: Vec<[u32; 4]> = (0..most).map(|_| [0; 4].map(|_| s.local(f))).collect();
    // The next block's words as they come: this thread's numbers, each tile's two matrices of codes; and each tile's four
    // rows' scales, a word two blocks'.
    let next_x = [s.local(v4), s.local(v4)];
    let next_w: Vec<[u32; 2]> = (0..most).map(|_| [s.local(ma), s.local(ma)]).collect();
    let next_d: Vec<[u32; 4]> = (0..most).map(|_| [0; 4].map(|_| s.local(u))).collect();
    s.when(live, |s| {
        let tiles_c = s.cu(tiles);
        // This subgroup's tiles of rows: `most` of them, or where the tiles do not go even, `least` for some.
        let from = s.imul(share, tiles_c);
        let t0 = s.udiv(from, shares_c);
        let to = s.iadd(from, tiles_c);
        let t1 = s.udiv(to, shares_c);
        let col = s.umod(lane, c16); // its column of a tile's sums, and row of the weights' matrix
        let g = s.udiv(lane, c16); // the rows 4 j + g of a tile whose sums it holds
        let (maker, quarter) = (s.udiv(lane, c4), s.umod(lane, c4)); // the position it makes limbs of, and which 8 of a block's numbers
        let first = s.iadd(first, wave);
        let first = s.imul(first, c16);
        let c128 = s.cu(128);
        let limbs_at = s.imul(wave, c128);
        let downs_at = s.imul(wave, c16);
        // A position past the last is computed again from that one, and not written.
        let last = s.op(op::I_SUB, u, &[count, c1]);
        let pos = s.iadd(first, maker);
        let pos = s.umin(pos, last);
        let pos = s.iadd(pos, start);
        let row4 = s.cu(blocks * 8);
        let xbase = s.imul(pos, row4);
        let q2 = s.imul(quarter, c2);
        let xbase = s.iadd(xbase, q2);
        let last_row = s.cu(rows - 1);
        let row16 = s.cu(blocks * 2);
        let scales = s.cu(rows * blocks * 8);
        let half_blocks = s.cu(blocks / 2);
        // By tile: whether this subgroup has it, its first row's codes, the words of this thread's four rows' scales.
        let (mut has, mut wbase, mut dbase) = (vec![], vec![], vec![]);
        for t in 0..most as u32 {
            let ct = s.cu(t);
            let tile = s.iadd(t0, ct);
            has.push((uneven && t >= least).then(|| s.ult(tile, t1)));
            let r0 = s.imul(tile, c16);
            wbase.push(s.imul(r0, row16));
            let r0g = s.iadd(r0, g);
            dbase.push([0u32, 1, 2, 3].map(|j| {
                let cj = s.cu(4 * j);
                let r = s.iadd(r0g, cj);
                let r = s.umin(r, last_row);
                let at = s.imul(r, half_blocks);
                s.iadd(at, scales)
            }));
        }
        for &v in tot.iter().flatten() {
            s.store(v, zero_f);
        }
        // `body` in a basic block of its own, under a condition that holds for every run and that the compiler cannot know to hold,
        // each time another.
        let conditions = std::cell::Cell::new(0u32);
        let apart = |s: &mut Spv, body: &mut dyn FnMut(&mut Spv)| {
            conditions.set(conditions.get() + 1);
            let other = s.cu(0xffff_f000 + conditions.get());
            let boolean = s.boolean();
            let holds = s.op(op::I_NOT_EQUAL, boolean, &[run, other]);
            s.when(holds, |s| body(s));
        };
        // Workgroup memory as the subgroup's threads left it, for all of them: no wait for another subgroup.
        let fence = |s: &mut Spv| {
            let (scope, sem) = (s.cu(3), s.cu(0x108));
            s.act(op::CONTROL_BARRIER, &[scope, scope, sem]);
        };
        let mut ok = 0;
        for (k, (m, held)) in [(mc, c4), (ma, c16), (mbu, c16), (mbi, c16)].into_iter().enumerate() {
            let len = s.op(op::COOPERATIVE_MATRIX_LENGTH, u, &[m]);
            let same = s.ieq(len, held);
            ok = if k == 0 { same } else { s.and(ok, same) };
        }
        // Block b's numbers, tile t's codes of it, and the tile's scales of blocks 2 c and 2 c + 1, asked of the memory.
        let ask_x = |s: &mut Spv, b: u32| {
            let b8 = s.imul(b, c8);
            let at = s.iadd(xbase, b8);
            for (e, &var) in next_x.iter().enumerate() {
                let ce = s.cu(e as u32);
                let at = s.iadd(at, ce);
                let px = s.at(op::STORAGE_BUFFER, v4, x, at);
                let v = s.load(v4, px);
                s.store(var, v);
            }
        };
        let ask_w = |s: &mut Spv, t: usize, b: u32| {
            let b2 = s.imul(b, c2);
            let at = s.iadd(wbase[t], b2);
            for (e, &var) in next_w[t].iter().enumerate() {
                let ce = s.cu(e as u32);
                let at = s.iadd(at, ce);
                let pa = s.at(op::STORAGE_BUFFER, u4, w16, at);
                let m = s.mload(ma, pa, op::ROW_MAJOR, row16);
                s.store(var, m);
            }
        };
        let ask_d = |s: &mut Spv, t: usize, c: u32| {
            for j in 0..4 {
                let at = s.iadd(dbase[t][j], c);
                let pw = s.at(op::STORAGE_BUFFER, u, w, at);
                let v = s.load(u, pw);
                s.store(next_d[t][j], v);
            }
        };
        ask_x(s, c0);
        for t in 0..most {
            ask_w(s, t, c0);
            ask_d(s, t, c0);
        }
        let pairs = s.cu(blocks / 2);
        let (last_pair, last_block) = (s.cu(blocks / 2 - 1), s.cu(blocks - 1));
        s.range(c0, pairs, c1, |s, c| {
            let next_pair = s.iadd(c, c1);
            let next_pair = s.umin(next_pair, last_pair);
            let c2b = s.imul(c, c2);
            for k in 0..2u32 {
                let ck = s.cu(k);
                let b = s.iadd(c2b, ck);
                let next = s.iadd(b, c1);
                let next = s.umin(next, last_block);
                let mut xs = vec![];
                for var in next_x {
                    let v = s.load(v4, var);
                    xs.extend((0..4).map(|e| s.op(op::COMPOSITE_EXTRACT, f, &[v, e])));
                }
                apart(s, &mut |s| ask_x(s, next));
                // `super::block_limbs`'s arithmetic: the block's largest magnitude, its power of two, each number's int32.
                let magnitude = s.cu(0x7fff_ffff);
                let mut top = c0;
                for &v in &xs {
                    let bits = s.bitcast(u, v);
                    let bits = s.op(op::BITWISE_AND, u, &[bits, magnitude]);
                    top = s.umax(top, bits);
                }
                let scope = s.cu(3);
                let top = s.op(op::GROUP_NON_UNIFORM_U_MAX, u, &[scope, 3, top, c4]); // ClusteredReduce over the position's threads
                let c23 = s.cu(23);
                let top = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[top, c23]);
                let top = s.bitcast(i, top);
                let k157 = s.ci(157);
                let shift = s.op(op::I_SUB, i, &[k157, top]);
                let k126 = s.ci(126);
                let boolean = s.boolean();
                let over = s.op(op::S_GREATER_THAN, boolean, &[shift, k126]);
                let shift = s.select(i, over, k126, shift);
                let k127 = s.ci(127);
                let up = s.op(op::I_ADD, i, &[shift, k127]);
                let up = s.op(op::SHIFT_LEFT_LOGICAL, i, &[up, c23]);
                let up = s.bitcast(f, up);
                let down = s.op(op::I_SUB, i, &[k127, shift]);
                let down = s.op(op::SHIFT_LEFT_LOGICAL, i, &[down, c23]);
                let down = s.bitcast(f, down);
                // Four numbers' int32s turned about, limb j's word byte j of each, into its place among the position's.
                let half = s.udiv(quarter, c2);
                let within = s.umod(quarter, c2);
                let within = s.imul(within, c2);
                let at0 = s.imul(half, c16);
                let at0 = s.iadd(at0, maker);
                let at0 = s.iadd(at0, limbs_at);
                let pu = s.ptr(op::WORKGROUP, u);
                for (n, four) in xs.chunks(4).enumerate() {
                    let v: Vec<u32> = four
                        .iter()
                        .map(|&v| {
                            let scaled = s.fmul(v, up);
                            let m = s.op(op::CONVERT_F_TO_S, i, &[scaled]);
                            s.bitcast(b4, m)
                        })
                        .collect();
                    let shuffle = |s: &mut Spv, a: u32, b: u32, pick: [u32; 4]| s.op(op::VECTOR_SHUFFLE, b4, &[a, b, pick[0], pick[1], pick[2], pick[3]]);
                    let p01 = shuffle(s, v[0], v[1], [0, 4, 1, 5]);
                    let q01 = shuffle(s, v[0], v[1], [2, 6, 3, 7]);
                    let p23 = shuffle(s, v[2], v[3], [0, 4, 1, 5]);
                    let q23 = shuffle(s, v[2], v[3], [2, 6, 3, 7]);
                    let words = [shuffle(s, p01, p23, [0, 1, 4, 5]), shuffle(s, p01, p23, [2, 3, 6, 7]), shuffle(s, q01, q23, [0, 1, 4, 5]), shuffle(s, q01, q23, [2, 3, 6, 7])];
                    let cn = s.cu(n as u32);
                    let place = s.iadd(within, cn);
                    for (j, word) in words.into_iter().enumerate() {
                        let word = s.bitcast(u, word);
                        let cj = s.cu(32 * j as u32);
                        let at = s.iadd(at0, cj);
                        let to = s.op(op::ACCESS_CHAIN, pu, &[limbs, at, place]);
                        s.store(to, word);
                    }
                }
                let lead = s.ieq(quarter, c0);
                s.when(lead, |s| {
                    let at = s.iadd(downs_at, maker);
                    let to = s.at(op::WORKGROUP, f, downs, at);
                    s.store(to, down);
                });
                fence(s);
                let limb: Vec<[u32; 2]> = (0..4u32)
                    .map(|j| {
                        [0u32, 1].map(|ks| {
                            let o = s.cu(32 * j + 16 * ks);
                            let at = s.iadd(o, limbs_at);
                            let from = s.at(op::WORKGROUP, u4, limbs, at);
                            s.mload(if j == 3 { mbi } else { mbu }, from, op::COLUMN_MAJOR, c1)
                        })
                    })
                    .collect();
                let at = s.iadd(downs_at, col);
                let from = s.at(op::WORKGROUP, f, downs, at);
                let down = s.load(f, from);
                fence(s);
                let (k15, k8, k16) = (s.cf(12_582_912.0), s.cf(256.0), s.cf(65536.0));
                for t in 0..most {
                    let work = |s: &mut Spv| {
                        let a = next_w[t].map(|var| s.load(ma, var));
                        // Each limb's sum over the block, below 2^20 in size, begun at 1.5 2^23's bits; then f32(2^8 s1 + s0) and
                        // f32(2^8 s3 + s2) with their one rounding, and the output's sum as `super::product` adds it.
                        let sums = [0usize, 1, 2, 3].map(|j| {
                            let signs = if j == 3 { op::ALL_SIGNED } else { 0xd };
                            let sum = s.mma(mc, a[0], limb[j][0], begin, signs);
                            s.mma(mc, a[1], limb[j][1], sum, signs)
                        });
                        for j in 0..4usize {
                            let part = sums.map(|m| {
                                let v = s.op(op::COMPOSITE_EXTRACT, i, &[m, j as u32]);
                                let v = s.bitcast(f, v);
                                s.fsub(v, k15)
                            });
                            let low = s.fma(part[1], k8, part[0]);
                            let high = s.fma(part[3], k8, part[2]);
                            let both = s.fma(high, k16, low);
                            let scaled = s.fmul(both, down);
                            let pair = s.load(u, next_d[t][j]);
                            let pair = s.bitcast(h2, pair);
                            let d = s.op(op::COMPOSITE_EXTRACT, h, &[pair, k]);
                            let d = s.op(op::F_CONVERT, f, &[d]);
                            let before = s.load(f, tot[t][j]);
                            let after = s.fma(d, scaled, before);
                            s.store(tot[t][j], after);
                        }
                    };
                    match has[t] {
                        Some(has) => s.when(has, work),
                        None => apart(s, &mut |s| work(s)),
                    }
                    apart(s, &mut |s| {
                        ask_w(s, t, next);
                        if k == 1 {
                            ask_d(s, t, next_pair);
                        }
                    });
                }
            }
        });
        // The outputs, each where it falls inside the rows and the positions.
        let rows_c = s.cu(rows);
        let (row_c, at_c) = (s.cu(row), s.cu(at));
        let p = s.iadd(first, col);
        let inp = s.ult(p, count);
        let p = s.iadd(p, start);
        let o = s.imul(p, row_c);
        let o = s.iadd(o, at_c);
        for t in 0..most {
            let ct = s.cu(t as u32);
            let tile = s.iadd(t0, ct);
            let mine = s.ult(tile, t1);
            let r0 = s.imul(tile, c16);
            let r0 = s.iadd(r0, g);
            for j in 0..4u32 {
                let cj = s.cu(4 * j);
                let r = s.iadd(r0, cj);
                let inr = s.ult(r, rows_c);
                let inside = s.and(inr, inp);
                let inside = s.and(inside, mine);
                let v = s.load(f, tot[t][j as usize]);
                let v = s.select(f, ok, v, nan);
                s.when(inside, |s| {
                    let at = s.iadd(o, r);
                    let py = s.at(op::STORAGE_BUFFER, f, y, at);
                    s.store(py, v);
                });
            }
        }
    });
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::super::{check, placed};
    use super::*;
    use crate::search::bench::read_back;

    /// A form for each count of rows, the lists a tune writes, and which products there is a kernel for.
    #[test]
    fn the_forms_and_what_they_serve() {
        assert_eq!([260, 324, 256].map(|rows| form_for(rows).to_string()), ["4x2", "5x2", "4x2"]);
        assert_eq!((grid(260, form_for(260)), grid(324, form_for(324))), ([32, 5, 1], [32, 5, 1]));
        assert!(serves(Codes::Q8, 260, 8192) && serves(Codes::Q8, 324, 10240) && !serves(Codes::Q8, 2048, 4096) && !serves(Codes::Q6k, 260, 8192) && !serves(Codes::Q8, 260, 8224) && !serves(Codes::Q8, 100, 8192));
        let asked: placed::Asked = "q8@8192:few=held4x2,q8@4096:mid=64x32x2x2".parse().expect("a list");
        assert_eq!(asked.to_string(), "q8@8192:few=held4x2,q8@4096:mid=64x32x2x2");
        assert!(asked.take(Codes::Q8, 260, 8192) == Some(placed::Take::Held("4x2".parse().unwrap())) && asked.of(Codes::Q8, 260, 8192).is_none() && asked.of(Codes::Q8, 2048, 4096).is_some());
        for wrong in ["q8@8192:tall=held4x2", "q6k@8192:few=held4x2", "q8@8192:few=held9x2", "q8@8192:few=held4x3", "q8@8192:few=held4"] {
            assert!(wrong.parse::<placed::Asked>().is_err(), "{wrong}");
        }
        let ((marker, constants), grid) = kernel(form_for(260), 260, 8192, 260, 0, Some((TURN, TURN)));
        assert_eq!((marker.as_str(), constants.len(), grid), ("mma held 260 256 260 0 4x2 1024 1024", 0, [32, 5, 1]));
        assert_eq!(super::super::from_marker(&marker).map(|m| m.0), Some(product(260, 256, form_for(260), 260, 0, Some((TURN, TURN)))));
    }

    /// On the GPU: every output the CPU's arithmetic's (`check::product`), in every form, for runs that end inside a
    /// workgroup, into a wider row, and in turns.
    #[test]
    fn the_outputs_of_the_cpu_s_arithmetic() {
        let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
        if !super::super::way().placed || !holds(&gpu) {
            eprintln!("not run: this card's threads hold other parts of the units' matrices");
            return;
        }
        let words = |v: &[u32]| gpu.weights(&v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let mut other: Vec<String> = vec![];
        for (rows, cols) in [(260usize, 640usize), (324, 128), (256, 64)] {
            let blocks = cols / 32;
            let w = check::random(Codes::Q8, rows, cols, 21 + rows as u64, false);
            let x = check::inputs(150, cols, 22);
            let (wb, xb) = (words(&w), words(&x.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()));
            let want = check::product(Codes::Q8, &w, rows, blocks, 0, &x, &(0..150).collect::<Vec<usize>>());
            let (row, at) = (rows + 7, 3);
            for form in FORMS.into_iter().chain([form_for(rows), Form { tiles: 1, waves: 1 }]) {
                for (count, turns) in [(37usize, vec![None]), (150, vec![None]), (150, vec![Some((0, 64)), Some((64, 64)), Some((128, 64)), Some((192, 64))])] {
                    let y = gpu.storage((150 * row * 4) as u64);
                    let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
                    gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, count));
                    let kernels: Vec<wgpu::ComputePipeline> = turns.iter().map(|&turn| gpu.spirv_kernel(&product(rows as u32, blocks as u32, form, row as u32, at as u32, turn), &[true, false, false, false])).collect();
                    let binds: Vec<wgpu::BindGroup> = kernels.iter().map(|kernel| gpu.bind(kernel, &[&pos, &wb, &xb, &y])).collect();
                    let [positions, gy, gz] = grid(rows, form);
                    let steps: Vec<_> = kernels.iter().zip(&binds).map(|(kernel, bind)| (kernel, bind, (count.div_ceil(positions as usize) as u32, gy, gz))).collect();
                    let got = read_back(&gpu, &steps, &y, count * row);
                    let wrong = (0..count).flat_map(|p| (0..row).map(move |r| (p, r))).filter(|&(p, r)| got[p * row + r] != if (at..at + rows).contains(&r) { want[p * rows + r - at].to_bits() } else { 0 }).count();
                    if wrong > 0 {
                        other.push(format!("{form}, {count} positions of {rows} x {cols} in {} turns: {wrong} words", turns.len()));
                    }
                }
            }
        }
        assert!(other.is_empty(), "other words:\n{}", other.join("\n"));
    }
}
