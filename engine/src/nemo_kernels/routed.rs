//! The picks' outputs added up in the order of the picks, wherever each was computed, and normed.
//!
//! ```text
//! r = fma(w_9, r_9, .. fma(w_1, r_1, fma(w_0, r_0, +0)))        n = mul(mul(r, rsqrt(fma(V(r, r), 1/latent, eps))), norm)
//! ```

use super::{Access, Bound, Kernel, NONE, POS, WHOLE_V, fast, picked_words, sum_v};
use crate::functions::{self, hex, rsqrt};
use crate::nemo::shape::Moe;
use std::sync::Arc;

/// Picks whose numbers a thread asks for together.
const AT_ONCE: usize = 16;

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the outputs of the picks in VRAM, [row][pick][latent] | read |
/// | 2 | the outputs of the CPU's picks, [row][pick][latent] | read |
/// | 3 | `Buf::Picked`: a pick whose slot is NONE is taken from binding 2 | read |
/// | 4 | the norm, [latent] | read |
/// | 5 | n, [row][latent] | write |
///
/// Dispatch (rows, 1, 1).
pub fn routed(m: Moe, eps: f32) -> Kernel {
    use Access::*;
    assert!(m.latent % 4 == 0);
    // The picks' numbers are asked for a few at a time, all before the first is used: `back` lies in RAM, a microsecond away.
    let picks: String = (0..m.used)
        .step_by(AT_ONCE)
        .map(|first| {
            let some = |line: &dyn Fn(usize) -> String| (first..m.used.min(first + AT_ONCE)).map(line).collect::<String>();
            let what = some(&|k| format!("        let w{k} = bitcast<f32>(picked[row * PICKED + USED + {k}u]);\n        let slot{k} = picked[row * PICKED + 2u * USED + {k}u];\n        var one{k}: vec4<f32>;\n"));
            let reads = some(&|k| format!("        if (slot{k} == {NONE}u) {{\n            one{k} = back[at + {k}u * ROW];\n        }} else {{\n            one{k} = outs[at + {k}u * ROW];\n        }}\n"));
            what + &reads + &some(&|k| format!("        s = fma(vec4(w{k}), one{k}, s);\n"))
        })
        .collect();
    let text = format!(
        "{POS}{}{WHOLE_V}
const ROW = {row}u;       // vec4 of a pick's output
const PARTS = {parts}u;     // a thread has the vec4 l, l + 256, ... of it
const USED = {used}u;
const PICKED = {picked}u;    // words of a row of `picked`

@group(0) @binding(1) var<storage, read> outs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> back: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> picked: array<u32>;
@group(0) @binding(4) var<storage, read> norm: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> sum: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.x;
    var r: array<vec4<f32>, PARTS>;
    var squares = vec4<f32>();
    for (var p = 0u; p < PARTS; p++) {{
        let i = lane + 256u * p;
        if (i < ROW) {{
        let at = row * USED * ROW + i;
        var s = vec4<f32>();
{picks}        r[p] = s;
        squares = fma(s, s, squares);
        }}
    }}
    let f = rsqrt_(fma(whole_v(lane, squares), {per}, {eps}));
    for (var p = 0u; p < PARTS; p++) {{
        let i = lane + 256u * p;
        if (i < ROW) {{
            sum[row * ROW + i] = mul4_(mul4_(r[p], vec4(f)), norm[i]);
        }}
    }}
}}
",
        functions::wgsl(),
        row = m.latent / 4,
        parts = (m.latent / 4).div_ceil(256),
        used = m.used,
        picked = picked_words(m.used),
        per = hex(1.0 / m.latent as f32),
        eps = hex(eps),
    );
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run(groups[0] as usize, &|row| {
            fast(|| {
                let picked = &b.u32s(3)[row * picked_words(m.used)..][..picked_words(m.used)];
                // Safety: a row of its own for each task.
                let out = unsafe { b.f32s_mut(5, row * m.latent..(row + 1) * m.latent) };
                out.fill(0.0);
                for k in 0..m.used {
                    let w = f32::from_bits(picked[m.used + k]);
                    let from = if picked[2 * m.used + k] == NONE { 2 } else { 1 };
                    for (s, v) in out.iter_mut().zip(&b.f32s(from)[(row * m.used + k) * m.latent..]) {
                        *s = w.mul_add(*v, *s);
                    }
                }
                let f = rsqrt(sum_v(out.iter().map(|&r| (r, r))).mul_add(1.0 / m.latent as f32, eps));
                for (s, w) in out.iter_mut().zip(b.f32s(4)) {
                    *s = *s * f * *w;
                }
            })
        });
    };
    Kernel { name: format!("routed {} of {}", m.used, m.latent), text, constants: vec![], access: vec![Uniform, Read, Read, Read, Read, Write], twin: Arc::new(twin) }
}

/// A workgroup a row.
pub fn groups(count: usize) -> [u32; 3] {
    [count as u32, 1, 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::shape::Shape;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};

    /// Rows of picks, every third from the CPU, its place in the other buffer poisoned.
    fn room(m: Moe, rows: usize) -> Room {
        let (mut outs, mut back) = (numbers(1, rows * m.used * m.latent, 5.0), numbers(1, rows * m.used * m.latent, 5.0));
        let mut picked = vec![];
        for row in 0..rows {
            let ours = |k: usize| (row + k) % 3 == 0;
            picked.extend((0..m.used as u32).map(|k| k + 1));
            picked.extend(numbers(40 + row as u64, m.used, 0.4).iter().map(|w| w.abs().to_bits()));
            picked.extend((0..m.used).map(|k| if ours(k) { NONE } else { k as u32 }));
            picked.resize((row + 1) * picked_words(m.used), 0xdead_beef);
            for k in 0..m.used {
                let other = if ours(k) { &mut outs } else { &mut back };
                other[(row * m.used + k) * m.latent..][..m.latent].fill(f32::NAN);
            }
        }
        Room::new(Pos { count: rows as u32, ..Pos::default() }, [floats(&outs), floats(&back), picked, floats(&numbers(5, m.latent, 1.0)), vec![0; rows * m.latent]])
    }

    #[test]
    fn the_twin_is_the_formula_wherever_a_pick_was_computed() {
        let (m, eps) = (Shape::small(6).moe, 1e-5f32);
        let mut r = room(m, 4);
        r.twin(&routed(m, eps), groups(4));
        let (all, picked, norm, got) = (numbers(1, 4 * m.used * m.latent, 5.0), r.0[3].clone(), r.f32s(4), r.f32s(5));
        for row in 0..4 {
            let sum: Vec<f64> = (0..m.latent).map(|i| (0..m.used).map(|k| f32::from_bits(picked[row * picked_words(m.used) + m.used + k]) as f64 * all[(row * m.used + k) * m.latent + i] as f64).sum()).collect();
            let scale = (sum.iter().map(|s| s * s).sum::<f64>() / m.latent as f64 + eps as f64).sqrt();
            for i in 0..m.latent {
                let want = sum[i] / scale * norm[i] as f64;
                assert!((got[row * m.latent + i] as f64 - want).abs() < 2e-6, "row {row}, {i}: {} for {want}", got[row * m.latent + i]);
            }
        }
    }

    #[test]
    fn texts_and_the_card() {
        for m in [Shape::nano().moe, Shape::small(6).moe] {
            let kernel = routed(m, 1e-5);
            text_is_sound(&kernel);
            same_on_the_card(&kernel, &room(m, 7), groups(7));
        }
    }
}
