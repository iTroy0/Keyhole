//! The ten picks of a position, their weights, their places in VRAM, and the row the CPU's part of the stage reads.
//!
//! ```text
//! p = sigmoid(l)      the picks are those of the greatest add(p, bias), of equal ones the lower expert: E_0, E_1, ...
//! W = max(((p_E0 + p_E1) + ..) + p_E9, 2^-14)          w_i = mul(div(p_Ei, W), scale)
//! ```
//!
//! The bias is for the choice alone. The order of the choice is the order in which `routed` adds.

use super::{Access, Bound, Kernel, POS, fast, host_words, picked_words};
use crate::functions::{self, div, hex, sigmoid};
use crate::nemo::shape::Moe;
use std::sync::Arc;

/// The least sum of the picks' scores: 2^-14.
pub const LEAST: f32 = f32::from_bits((127 - 14) << 23);

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the router's outputs l, [row][experts] | read |
/// | 2 | the bias, [experts] | read |
/// | 3 | the stage's slots, [experts]: an expert's place in VRAM or NONE | read |
/// | 4 | the experts' input z, [row][latent] | read |
/// | 5 | `Buf::Picked`, [row][`picked_words`] | write |
/// | 6 | `Buf::HostIn`, [row][`host_words`]: z, then the row of `Picked` | write |
///
/// Dispatch (rows, 1, 1).
///
/// Each of 256 threads has the experts l, l + 256, ... The ranks are counted in steps: first within blocks of 32 experts, of
/// which each keeps its best in order; then four such lists at a time make one, until one is left. An expert's rank in the
/// joined list is its place in its own and how many of each other list come before it: the keys greater than its own, and in a
/// list of lower experts the equal ones too. So a thread looks at some 100 keys, not at all 512: 5.0 us for 24.5 on an RX 7900 GRE.
/// Where a position picks more than 16, the lists would not fit a workgroup's 32 KB, and all experts are one block.
pub fn pick(m: Moe) -> Kernel {
    use Access::*;
    let (picked, host) = (picked_words(m.used), host_words(m.latent, m.used));
    // The number of blocks is a power of 4, so that every list has as many keys as the others.
    let block = if m.used <= 16 { 32 } else { m.experts };
    let mut lists = 1;
    while block * lists < m.experts {
        lists *= 4;
    }
    let step = if block % 16 == 0 { 16 } else { 1 };
    let (padded, mut kept) = (block * lists, m.used.min(block));
    let list = |i: usize, places: usize| format!("var<workgroup> key{i}: array<f32, {places}>;\nvar<workgroup> who{i}: array<u32, {places}>;\n");
    let (first, mut last, mut memory, mut joins) = (kept, 0, list(0, lists * kept), String::new());
    while lists > 1 {
        let next = m.used.min(4 * kept);
        let looks = at_once(kept, &|i| format!("let look{i} = key#FROM#[other * #KEPT#u + {i}u];"), &|i| format!("rank += u32(look{i} > own || (look{i} == own && other < mine));"));
        joins += &JOIN.replace("LOOKS\n", &looks).replace("#FROM#", &last.to_string()).replace("#TO#", &(last + 1).to_string()).replace("#LISTS#", &lists.to_string()).replace("#KEPT#", &kept.to_string()).replace("#NEXT#", &next.to_string());
        (lists, kept, last) = (lists / 4, next, last + 1);
        memory += &list(last, lists * kept);
    }
    let text = format!(
        "{POS}{}
const EXPERTS = {experts}u;
const USED = {used}u;
const LATENT = {latent}u;
const PICKED = {picked}u;   // words of a row of `picked`
const HOST = {host}u;       // words of a row of `host`

@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> slots: array<u32>;
@group(0) @binding(4) var<storage, read> z: array<u32>;
@group(0) @binding(5) var<storage, read_write> picked: array<u32>;
@group(0) @binding(6) var<storage, read_write> host: array<u32>;

var<workgroup> scores: array<f32, EXPERTS>;
var<workgroup> keys: array<f32, {padded}>; // past the experts a key below all others
var<workgroup> used: array<f32, USED>;  // the picks' scores
var<workgroup> whole: f32;
{memory}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.x;
    for (var i = lane; i < LATENT; i += 256u) {{
        host[row * HOST + i] = z[row * LATENT + i];
    }}
    for (var e = lane; e < {padded}u; e += 256u) {{
        if (e < EXPERTS) {{
            let p = sigmoid_(logits[row * EXPERTS + e]);
            scores[e] = p;
            keys[e] = add_(p, bias[e]);
        }} else {{
            keys[e] = -0x1.fffffep127f;
        }}
    }}
    workgroupBarrier();
    for (var e = lane; e < {padded}u; e += 256u) {{
        let own = keys[e];
        let first = e / {block}u * {block}u;
        var rank = 0u;
        for (var f = first; f < first + {block}u; f += {step}u) {{
{ranks}        }}
        if (rank < {kept}u) {{
            key0[e / {block}u * {kept}u + rank] = own;
            who0[e / {block}u * {kept}u + rank] = e;
        }}
    }}
    workgroupBarrier();
{joins}    for (var i = lane; i < USED; i += 256u) {{
        used[i] = scores[who{last}[i]];
    }}
    workgroupBarrier();
    if (lane == 0u) {{
        var sum = used[0];
        for (var i = 1u; i < USED; i++) {{
            sum = add_(sum, used[i]);
        }}
        whole = max(sum, {least});
    }}
    workgroupBarrier();
    for (var i = lane; i < USED; i += 256u) {{
        let e = who{last}[i];
        let weight = bitcast<u32>(mul_(div_(used[i], whole), {scale}));
        let slot = slots[e];
        let here = row * PICKED + i;
        let there = row * HOST + LATENT + i;
        picked[here] = e;
        picked[here + USED] = weight;
        picked[here + 2u * USED] = slot;
        host[there] = e;
        host[there + USED] = weight;
        host[there + 2u * USED] = slot;
    }}
}}
",
        functions::wgsl(),
        kept = first,
        ranks = at_once(step, &|i| format!("let other{i} = keys[f + {i}u];"), &|i| format!("rank += u32(other{i} > own || (other{i} == own && f + {i}u < e));")),
        experts = m.experts,
        used = m.used,
        latent = m.latent,
        least = hex(LEAST),
        scale = hex(m.scale),
    );
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run(groups[0] as usize, &|row| {
            fast(|| {
                let p: Vec<f32> = b.f32s(1)[row * m.experts..][..m.experts].iter().map(|&l| sigmoid(l)).collect();
                let key: Vec<f32> = p.iter().zip(b.f32s(2)).map(|(p, bias)| p + bias).collect();
                let mut order: Vec<usize> = (0..m.experts).collect();
                order.sort_by(|&a, &b| key[b].partial_cmp(&key[a]).expect("no score is NaN").then(a.cmp(&b)));
                order.truncate(m.used);
                let whole = order[1..].iter().fold(p[order[0]], |w, &e| w + p[e]).max(LEAST);
                // Safety: a row of its own for each task.
                let (to, host) = unsafe { (b.u32s_mut(5, row * picked..(row + 1) * picked), b.u32s_mut(6, row * host..(row + 1) * host)) };
                for (i, &e) in order.iter().enumerate() {
                    to[i] = e as u32;
                    to[m.used + i] = (div(p[e], whole) * m.scale).to_bits();
                    to[2 * m.used + i] = b.u32s(3)[e];
                }
                host[..m.latent].copy_from_slice(&b.u32s(4)[row * m.latent..][..m.latent]);
                host[m.latent..][..3 * m.used].copy_from_slice(&to[..3 * m.used]);
            })
        });
    };
    Kernel { name: format!("pick {} of {}", m.used, m.experts), text, constants: vec![], access: vec![Uniform, Read, Read, Read, Read, Write, Write], twin: Arc::new(twin) }
}

/// Loads and what is done with each: all are asked for before the first is waited for. One at a time, a thread waits some 50 ns
/// for each key it looks at.
fn at_once(count: usize, load: &dyn Fn(usize) -> String, then: &dyn Fn(usize) -> String) -> String {
    (0..count).map(load).chain((0..count).map(then)).map(|line| format!("            {line}\n")).collect()
}

/// Four lists of KEPT keys, the greatest first, become one of NEXT.
const JOIN: &str = "    for (var c = lane; c < #LISTS#u * #KEPT#u; c += 256u) {
        let mine = c / #KEPT#u;
        let own = key#FROM#[c];
        var rank = c % #KEPT#u;
        let first = mine & ~3u;
        for (var other = first; other < first + 4u; other++) {
            if (other == mine) {
                continue;
            }
LOOKS
        }
        if (rank < #NEXT#u) {
            key#TO#[mine / 4u * #NEXT#u + rank] = own;
            who#TO#[mine / 4u * #NEXT#u + rank] = who#FROM#[c];
        }
    }
    workgroupBarrier();
";

/// A workgroup a row.
pub fn groups(count: usize) -> [u32; 3] {
    [count as u32, 1, 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::shape::Shape;
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};
    use crate::nemo_kernels::{NONE, Pos};

    fn room(m: Moe, rows: usize, logits: &[f32]) -> Room {
        let slots: Vec<u32> = (0..m.experts as u32).map(|e| if e % 3 == 0 { e / 3 } else { NONE }).collect();
        let rest = [floats(logits), floats(&numbers(2, m.experts, 0.02)), slots, floats(&numbers(3, rows * m.latent, 1.0)), vec![9; rows * picked_words(m.used)], vec![9; rows * host_words(m.latent, m.used)]];
        Room::new(Pos { count: rows as u32, ..Pos::default() }, rest)
    }

    #[test]
    fn ten_weights_by_hand() {
        // Ten experts with a logit of 0 have p = 1/2 and a sum of 5: each weight is 3.16 / 10. All others are far below.
        let m = Shape::nano().moe;
        let mut logits = vec![-30.0f32; m.experts];
        let ten = [500, 3, 7, 100, 101, 102, 255, 256, 257, 511];
        ten.iter().for_each(|&e| logits[e] = 0.0);
        let mut r = room(m, 1, &logits);
        r.0[2] = vec![0; m.experts]; // no bias
        r.twin(&pick(m), groups(1));
        assert_eq!(r.0[5][..10], [3, 7, 100, 101, 102, 255, 256, 257, 500, 511], "of equal ones the lower first");
        assert_eq!(f32::from_bits(r.0[5][10]), 0.1 * m.scale);
        assert_eq!((r.0[5][20], r.0[5][22]), (1, NONE), "expert 3 has slot 1, expert 100 none");
        assert_eq!((&r.0[6][..768], &r.0[6][768..]), (&r.0[4][..768], &r.0[5][..]), "the CPU's row is z and the picks");
        // The bias chooses and does not weigh; and all scores next to nothing are divided by 2^-14 at least.
        let mut r = room(m, 1, &vec![-30.0f32; m.experts]);
        r.0[2] = floats(&(0..m.experts).map(|e| e as f32 * 1e-3).collect::<Vec<_>>());
        r.twin(&pick(m), groups(1));
        assert_eq!(r.0[5][..3], [511, 510, 509]);
        let w = f32::from_bits(r.0[5][10]) as f64;
        assert!((w / ((-30f64).exp() / LEAST as f64 * 3.16) - 1.0).abs() < 1e-5, "{w}");
    }

    /// The order of the statements, which no text shows: a share of the sum first, then the factor, in 32 bits each.
    #[test]
    fn ten_weights_in_bits() {
        let m = Shape::nano().moe;
        let mut logits = vec![-30.0f32; m.experts];
        (0..10).for_each(|i| logits[50 * i] = 2.0 - 0.37 * i as f32); // the best first
        let mut r = room(m, 1, &logits);
        r.0[2] = vec![0; m.experts];
        r.twin(&pick(m), groups(1));
        let p: Vec<f32> = (0..10).map(|i| sigmoid(logits[50 * i])).collect();
        let whole = p[1..].iter().fold(p[0], |w, p| w + p);
        let bits = |of: &dyn Fn(f32) -> f32| p.iter().map(|&p| of(p).to_bits()).collect::<Vec<u32>>();
        let right = bits(&|p| div(p, whole) * m.scale);
        assert_eq!(r.0[5][10..20], right[..]);
        // These ten tell the other orders apart.
        assert_ne!(right, bits(&|p| div(p * m.scale, whole)));
        assert_ne!(right, bits(&|p| (div(p, whole) as f64 * 3.16) as f32));
    }

    /// Many experts of one key, in every block and across blocks; all of one key; keys that fall and that rise; as many picks as
    /// a joined list has keys, and all experts.
    #[test]
    fn equal_keys_and_other_numbers_of_experts() {
        for (experts, used) in [(512, 10), (512, 16), (512, 17), (33, 16), (32, 10), (31, 1), (129, 3), (1024, 16), (1024, 1024)] {
            let m = Moe { experts, used, ..Shape::small(6).moe };
            let kernel = pick(m);
            text_is_sound(&kernel);
            let mut logits: Vec<f32> = numbers(experts as u64, experts, 1.5).iter().map(|l| l.round()).collect();
            logits.extend(vec![0.0; experts]);
            logits.extend((0..experts).map(|e| e as f32 / 100.0));
            logits.extend((0..experts).map(|e| e as f32 / -100.0));
            logits.extend((0..experts).map(|e| if e % 32 == 31 { 2.0 } else { -30.0 }));
            let mut r = room(m, 5, &logits);
            r.0[2] = vec![0; experts];
            same_on_the_card(&kernel, &r, groups(5));
        }
    }

    #[test]
    fn texts_and_the_card() {
        for m in [Shape::nano().moe, Shape::small(6).moe] {
            let kernel = pick(m);
            text_is_sound(&kernel);
            let mut logits = numbers(1, 7 * m.experts, 3.0);
            logits[..m.experts].iter_mut().for_each(|l| *l = (*l * 2.0).round() / 2.0); // many equal ones in the first row
            let mut r = room(m, 7, &logits);
            same_on_the_card(&kernel, &r, groups(7));
            r.0[2] = vec![0; m.experts];
            same_on_the_card(&kernel, &r, groups(7));
        }
    }
}
