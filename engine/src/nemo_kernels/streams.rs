//! The three residual streams: what a part leaves is written back into them, and what the next part reads is read out of
//! them and normed, both in one kernel wherever a write is followed by a read.
//!
//! ```text
//! WRITE   s_k = fma(W_k, u, mul(M_k, s_k))                          u what a part leaves; behind experts u = add(shared, routed)
//! READ    a = fma(r2, s_2, fma(r1, s_1, mul(r0, s_0)))              f = rsqrt(fma(V(a, a), 1/width, eps))      out = mul(mul(a, f), norm)
//! ```
//!
//! A stream keeps only a share of itself, M_k: the file's mixes are diagonal, and the load refuses one that is not.
//!
//! On an RX 7900 GRE one position with one read takes 1.84 us and with two 2.2, where a barrier for each halving and the streams stored before
//! them took 2.7 and 3.8; 1,024 positions with two outputs added and two reads 0.234 ms for 0.317 (`kbench nemo streams`).

use super::{Access, Bound, Kernel, POS, WHOLE_V, fast, sum_v};
use crate::functions::{self, hex, rsqrt};
use std::sync::Arc;

/// What a `streams` kernel writes into the streams before it reads them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Written {
    /// The token's embedding into all three: the start of a pass.
    Start,
    /// A part's output.
    One,
    /// Two outputs, added first: the shared expert's and the routed experts'.
    Two,
}

/// Floats of a joint's numbers in `Buf::Joints`: W0 W1 W2 0, M0 M1 M2 0, the first read's r0 r1 r2 0, the second's.
pub const JOINT: usize = 16;

/// WRITE, then `reads` (1 or 2) READs.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the joint's numbers, `JOINT` floats | read |
/// | then | the norm of each READ, `width` floats each | read |
/// | then | what is written: `Start` the embedding, `One` the output, `Two` the two outputs, each [row][width] | read |
/// | then | the streams, [row][3][width] | write (read too, but for `Start`) |
/// | then | each READ's output, [row][width] | write |
///
/// Dispatch `groups`.
pub fn streams(width: usize, eps: f32, write: Written, reads: usize) -> Kernel {
    use Access::*;
    assert!((reads == 1 || reads == 2) && width % 4 == 0);
    let leaves = if write == Written::Two { 2 } else { 1 };
    let access = [Uniform, Read].into_iter().chain(vec![Read; reads + leaves]).chain(vec![Write; 1 + reads]).collect();
    // The bindings behind the joint's: norms, what is written, the streams, the outputs.
    let (norms, left, streams) = (2, 2 + reads, 2 + reads + leaves);
    let (row, parts) = (width / 4, (width / 4).div_ceil(256));
    let mut text = format!(
        "{POS}{}{WHOLE_V}
const ROW = {row}u;       // vec4 of a row of {width} numbers

@group(0) @binding(1) var<storage, read> joint: array<vec4<f32>, 4>;
@group(0) @binding({streams}) var<storage, read_write> streams: array<vec4<f32>>;   // [row][3][ROW]
",
        functions::wgsl(),
    );
    for i in 0..reads {
        text += &format!("@group(0) @binding({}) var<storage, read> norm{i}: array<vec4<f32>>;\n@group(0) @binding({}) var<storage, read_write> out{i}: array<vec4<f32>>;   // [row][ROW]\n", norms + i, streams + 1 + i);
    }
    for i in 0..leaves {
        text += &format!("@group(0) @binding({}) var<storage, read> left{i}: array<vec4<f32>>;   // [row][ROW]\n", left + i);
    }
    // A thread has the vec4 l, l + 256, ... of a row: its parts, which stand in the text one by one. All of them are asked for before the first
    // is used, and the streams are stored behind the norms, so that no barrier waits for the memory but the first.
    // A row of no whole number of parts has threads behind its end: they read its last vec4 and use nothing of it.
    let each = |line: &dyn Fn(usize) -> String| (0..parts).map(line).collect::<String>();
    let even = row % 256 == 0;
    let begins = if even { "lane" } else { "0u" };
    let place = |p: usize| if even { format!("{}u", 256 * p) } else { format!("i{p}") };
    let of_stream = |k: usize, p: usize| if even { format!("{}u", k * row + 256 * p) } else { format!("{}u + i{p}", k * row) };
    let places = if even { String::new() } else { each(&|p| format!("    let i{p} = min(lane + {}u, ROW - 1u);\n", 256 * p)) };
    let ask = each(&|p| match write {
        Written::Start => format!("    let u{p} = left0[at + {}];\n", place(p)),
        _ => {
            let left = (0..leaves).map(|i| format!("    let u{i}_{p} = left{i}[at + {}];\n", place(p))).collect::<String>();
            left + &(0..3).map(|k| format!("    let old{k}_{p} = streams[in_streams + {}];\n", of_stream(k, p))).collect::<String>()
        }
    });
    let new = each(&|p| match write {
        Written::Start => (0..3).map(|k| format!("    let s{k}_{p} = u{p};\n")).collect(),
        _ => {
            let u = if leaves == 2 { format!("    let u{p} = add4_(u0_{p}, u1_{p});\n") } else { format!("    let u{p} = u0_{p};\n") };
            u + &["x", "y", "z"].iter().enumerate().map(|(k, c)| format!("    let s{k}_{p} = fma(vec4(joint[0].{c}), u{p}, mul4_(vec4(joint[1].{c}), old{k}_{p}));\n")).collect::<String>()
        }
    });
    let read = |i: usize| {
        let r = 2 + i;
        format!("    var sum{i} = vec4<f32>();\n")
            + &each(&|p| format!("    let a{i}_{p} = fma(vec4(joint[{r}].z), s2_{p}, fma(vec4(joint[{r}].y), s1_{p}, mul4_(vec4(joint[{r}].x), s0_{p})));\n") + &if even { format!("    sum{i} = fma(a{i}_{p}, a{i}_{p}, sum{i});\n") } else { format!("    sum{i} = select(sum{i}, fma(a{i}_{p}, a{i}_{p}, sum{i}), lane + {}u < ROW);\n", 256 * p) })
    };
    let whole = if reads == 2 { "let v = whole_v2(lane, sum0, sum1);" } else { "let v = vec2(whole_v(lane, sum0), 0.0);" };
    let scale = |i: usize| format!("    let f{i} = rsqrt_(fma(v.{}, {}, {}));\n", ["x", "y"][i], hex(1.0 / width as f32), hex(eps));
    let store = each(&|p| {
        let all = (0..3).map(|k| format!("    streams[in_streams + {}] = s{k}_{p};\n", of_stream(k, p))).collect::<String>()
            + &(0..reads).map(|i| format!("    out{i}[at + {0}] = mul4_(mul4_(a{i}_{p}, vec4(f{i})), norm{i}[{begins} + {0}]);\n", place(p))).collect::<String>();
        if even { all } else { format!("    if (lane + {}u < ROW) {{\n{all}    }}\n", 256 * p) }
    });
    text += &format!(
        "
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let at = group.x * ROW + {begins};
    let in_streams = group.x * 3u * ROW + {begins};
{places}{ask}{new}{}    {whole}
{}{store}}}
",
        (0..reads).map(read).collect::<String>(),
        (0..reads).map(scale).collect::<String>(),
    );

    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run(groups[0] as usize, &|row| {
            fast(|| {
                let (joint, at) = (b.f32s(1), row * width);
                // Safety: a row of its own for each task.
                let s = unsafe { b.f32s_mut(streams, 3 * at..3 * (at + width)) };
                let (s0, rest) = s.split_at_mut(width);
                let (s1, s2) = rest.split_at_mut(width);
                let one = &b.f32s(left)[at..][..width];
                match write {
                    Written::Start => [s0, s1, s2].into_iter().for_each(|s| s.copy_from_slice(one)),
                    _ => {
                        for (k, s) in [s0, s1, s2].into_iter().enumerate() {
                            for i in 0..width {
                                let u = if write == Written::Two { one[i] + b.f32s(left + 1)[at + i] } else { one[i] };
                                s[i] = joint[k].mul_add(u, joint[4 + k] * s[i]);
                            }
                        }
                    }
                }
                let s = &b.f32s(streams)[3 * at..][..3 * width];
                for i in 0..reads {
                    let r = &joint[8 + 4 * i..][..3];
                    let norm = &b.f32s(norms + i)[..width];
                    // Safety: as above.
                    let out = unsafe { b.f32s_mut(streams + 1 + i, at..at + width) };
                    for (e, a) in out.iter_mut().enumerate() {
                        *a = r[2].mul_add(s[2 * width + e], r[1].mul_add(s[width + e], r[0] * s[e]));
                    }
                    let f = rsqrt(sum_v(out.iter().map(|&a| (a, a))).mul_add(1.0 / width as f32, eps));
                    for (a, w) in out.iter_mut().zip(norm) {
                        *a = *a * f * *w;
                    }
                }
            })
        });
    };
    Kernel { name: format!("streams {width} {write:?} reads {reads}"), text, constants: vec![], access, twin: Arc::new(twin) }
}

/// A workgroup a row.
pub fn groups(count: usize) -> [u32; 3] {
    [count as u32, 1, 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};
    use crate::nemo_kernels::Pos;

    const ALL: [(Written, usize); 6] = [(Written::Start, 1), (Written::Start, 2), (Written::One, 1), (Written::One, 2), (Written::Two, 1), (Written::Two, 2)];

    fn room(width: usize, rows: usize, write: Written, reads: usize) -> Room {
        let row = |seed: u64, size: f32| floats(&numbers(seed, rows * width, size));
        let mut joint = numbers(1, JOINT, 0.5);
        joint.iter_mut().for_each(|v| *v = v.abs() + 0.1);
        let mut rest = vec![floats(&joint)];
        rest.extend((0..reads as u64).map(|i| floats(&numbers(10 + i, width, 1.0))));
        rest.extend((0..if write == Written::Two { 2 } else { 1 }).map(|i| row(20 + i, 2.0)));
        rest.push(floats(&numbers(30, 3 * rows * width, 3.0)));
        rest.extend((0..reads).map(|_| vec![7; rows * width]));
        Room::new(Pos { count: rows as u32, ..Pos::default() }, rest)
    }

    #[test]
    fn the_twin_is_the_formula() {
        let (width, rows, eps) = (256, 3, 1e-5f32);
        for (write, reads) in ALL {
            let (before, mut after) = (room(width, rows, write, reads), room(width, rows, write, reads));
            after.twin(&streams(width, eps, write, reads), groups(rows));
            let f = |r: &Room, i: usize| r.f32s(i).iter().map(|&v| v as f64).collect::<Vec<f64>>();
            let (joint, left, s) = (f(&before, 1), 2 + reads, 2 + reads + if write == Written::Two { 2 } else { 1 });
            for row in 0..rows {
                let u = |i: usize| f(&before, left)[row * width + i] + if write == Written::Two { f(&before, left + 1)[row * width + i] } else { 0.0 };
                let new = |k: usize, i: usize| if write == Written::Start { u(i) } else { joint[k] * u(i) + joint[4 + k] * f(&before, s)[(3 * row + k) * width + i] };
                for i in [0, 1, 100, 255] {
                    for k in 0..3 {
                        assert!((f(&after, s)[(3 * row + k) * width + i] - new(k, i)).abs() < 1e-6, "{write:?} stream {k}");
                    }
                }
                for read in 0..reads {
                    let a: Vec<f64> = (0..width).map(|i| (0..3).map(|k| joint[8 + 4 * read + k] * new(k, i)).sum()).collect();
                    let scale = (a.iter().map(|a| a * a).sum::<f64>() / width as f64 + eps as f64).sqrt();
                    for i in [0, 7, 255] {
                        let (got, want) = (f(&after, s + 1 + read)[row * width + i], a[i] / scale * f(&before, 2 + read)[i]);
                        assert!((got - want).abs() < 1e-6, "{write:?} read {read}: {got} for {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn texts_and_the_card() {
        for width in [32, 256, 1280, 1920, 3072] {
            for (write, reads) in ALL {
                let kernel = streams(width, 1e-5, write, reads);
                text_is_sound(&kernel);
                same_on_the_card(&kernel, &room(width, 5, write, reads), groups(5));
            }
        }
    }
}
