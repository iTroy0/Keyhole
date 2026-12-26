//! Weights read into the card's cache ahead of the kernel that multiplies by them. A small kernel waits more than it reads, and the
//! memory idles beside it; a `fetch` dispatched with it, with nothing between the two, reads there what a product behind them begins
//! with. It leaves nothing that a kernel reads, so every bit is the same with it or without.

use super::{Access, Kernel, POS};
use std::sync::Arc;

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | what is read, whole | read |
/// | 2 | `Buf::Sink`, which no kernel reads | write |
///
/// Dispatch `GROUPS`.
///
/// Each thread asks for eight vec4s at once, the workgroups taking 32 KB in turn. It writes only where the words it read come to a
/// value that they do not come to, so that a compiler keeps the reads.
pub fn fetch() -> Kernel {
    use Access::*;
    Kernel { name: "fetch".into(), text: [POS, TEXT].concat(), constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(|_, _| ()) }
}

/// More of them cost the kernel beside them more than the cache gives back.
pub const GROUPS: [u32; 3] = [16, 1, 1];

/// Bytes read beside a kernel of the streams, and beside the picks and their way to the CPU: 0.08 and 0.12 ms of a written token's 10.6
/// on an RX 7900 GRE. Beside the DeltaProduct or the attention's small kernels they gave 0.015 each.
pub const BESIDE_A_JOINT: u64 = 2 << 20;
pub const BESIDE_THE_PICKS: u64 = 3 << 20;

const TEXT: &str = "
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> sink: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let last = arrayLength(&w) - 1u;
    var all = vec4<u32>(pp.to);
    for (var at = group.x * 2048u + lane; at <= last; at += groups.x * 2048u) {
        let a = w[at];
        let b = w[min(at + 256u, last)];
        let c = w[min(at + 512u, last)];
        let d = w[min(at + 768u, last)];
        let e = w[min(at + 1024u, last)];
        let f = w[min(at + 1280u, last)];
        let g = w[min(at + 1536u, last)];
        let h = w[min(at + 1792u, last)];
        all ^= ((a ^ b) ^ (c ^ d)) ^ ((e ^ f) ^ (g ^ h));
    }
    if (all.x == 0x2545f491u && all.y == lane && all.z == 0x9e3779b9u) {
        sink[0] = all.w;
    }
}
";
