//! The logits a caller's pick needs (qwen4/few.rs, KEYHOLE_FEW=1): from the output's exact logits,
//! each position's rows at or above a threshold T less a margin, where at least k rows reach T,
//! written into RAM as (row, logit) pairs; a position with more than FEW_MOST of them, or k = 0
//! (a caller that reads every logit), has its whole row written instead.
//!
//! A position's state, FEW_STATE words of `state` from FEW_STATE * t: its largest logit (k::order's
//! integer, atomicMax), T (f32 bits), the count of its rows listed, then FEW_BINS counts of logits
//! BIN apart below the largest. `ask` is (k, the margin's f32 bits, 0, 0). In RAM (`few`): sixteen
//! words for the positions' counts (a count of FEW_DENSE: the whole row), then room for FEW_MOST pairs for each of `room`
//! positions (`few_out`), then as many whole rows.

use super::*;

pub const FEW_STATE: usize = 4 + FEW_BINS;
pub const FEW_BINS: usize = 256;
/// The pairs a position has room for in RAM.
pub const FEW_MOST: usize = 4096;
/// A position's count where its whole row is in RAM.
pub const FEW_DENSE: u32 = u32::MAX;
/// The workgroups of k::few_out in x.
pub const FEW_GROUPS: u32 = 64;

const FEW_COMMON: &str = r#"
const S = 260u;
const BINS = 256u;
const BIN = 0.5;
const MOST = 4096u;
const DENSE = 0xffffffffu;

// A float as an integer that sorts as the floats do.
fn order(f: f32) -> u32 {
    let u = bitcast<u32>(f);
    return select(u | 0x80000000u, ~u, (u >> 31u) == 1u);
}

fn unorder(k: u32) -> f32 {
    return bitcast<f32>(select(~k, k & 0x7fffffffu, (k >> 31u) == 1u));
}
"#;

/// Each position's state emptied (dispatch (positions at most, 1, 1)).
const PREP: &str = r#"
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read_write> state: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let t = group.x;
    if (t >= pp.count) {
        return;
    }
    for (var i = lane; i < S; i += 64u) {
        atomicStore(&state[t * S + i], 0u);
    }
}
"#;

/// Each position's largest logit (dispatch (ceil(ROWS / 256), 1, 1)).
const MAX: &str = r#"
override ROWS: u32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> ask: vec4<u32>;

var<workgroup> best: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (ask.x == 0u) {
        return;
    }
    let r = group.x * 256u + lane;
    for (var t = 0u; t < pp.count; t++) {
        var key = 0u;
        if (r < ROWS) {
            key = order(y[t * ROWS + r]);
        }
        best[lane] = key;
        for (var half = 128u; half > 0u; half >>= 1u) {
            workgroupBarrier();
            if (lane < half) {
                best[lane] = max(best[lane], best[lane + half]);
            }
        }
        workgroupBarrier();
        if (lane == 0u) {
            atomicMax(&state[t * S], best[0]);
        }
        workgroupBarrier();
    }
}
"#;

/// Where k > 1: each position's logits counted in BINS bins BIN wide below its largest
/// (dispatch (ceil(ROWS / 256), 1, 1)).
const HIST: &str = r#"
override ROWS: u32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> ask: vec4<u32>;

var<workgroup> counts: array<atomic<u32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (ask.x <= 1u) {
        return;
    }
    let r = group.x * 256u + lane;
    for (var t = 0u; t < pp.count; t++) {
        atomicStore(&counts[lane], 0u);
        workgroupBarrier();
        if (r < ROWS) {
            let at = (unorder(atomicLoad(&state[t * S])) - y[t * ROWS + r]) / BIN;
            if (at < f32(BINS)) {
                atomicAdd(&counts[u32(max(at, 0.0))], 1u);
            }
        }
        workgroupBarrier();
        let c = atomicLoad(&counts[lane]);
        if (c != 0u) {
            atomicAdd(&state[t * S + 3u + lane], c);
        }
        workgroupBarrier();
    }
}
"#;

/// Each position's T: k = 1, its largest logit; k > 1, two bins below the bin where the count
/// from the top reaches k (one for a logit's bin's rounding); k = 0, or no such bin: none
/// (dispatch (positions at most, 1, 1)).
const THRESHOLD: &str = r#"
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> ask: vec4<u32>;

var<workgroup> counts: array<u32, 256>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let t = group.x;
    if (t >= pp.count) {
        return;
    }
    for (var j = lane; j < BINS; j += 64u) {
        counts[j] = atomicLoad(&state[t * S + 3u + j]);
    }
    workgroupBarrier();
    if (lane == 0u) {
        let top = unorder(atomicLoad(&state[t * S]));
        var at = bitcast<f32>(0xff800000u);
        if (ask.x == 1u) {
            at = top;
        } else if (ask.x > 1u) {
            var sum = 0u;
            for (var j = 0u; j < BINS; j++) {
                sum += counts[j];
                if (sum >= ask.x) {
                    at = top - BIN * f32(j + 2u);
                    break;
                }
            }
        }
        atomicStore(&state[t * S + 1u], bitcast<u32>(at));
    }
}
"#;

/// The rows whose logit reaches each position's T less the margin, counted, and the first MOST
/// of them listed (in no set order); k = 0 counts every row (dispatch (ceil(ROWS / 256), 1, 1)).
const PICK: &str = r#"
override ROWS: u32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> ask: vec4<u32>;
@group(0) @binding(4) var<storage, read_write> list: array<u32>;

var<workgroup> found: atomic<u32>;
var<workgroup> base: u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let r = group.x * 256u + lane;
    let margin = bitcast<f32>(ask.y);
    for (var t = 0u; t < pp.count; t++) {
        if (lane == 0u) {
            atomicStore(&found, 0u);
        }
        workgroupBarrier();
        var at = 0xffffffffu;
        if (r < ROWS) {
            if (ask.x == 0u || y[t * ROWS + r] >= bitcast<f32>(atomicLoad(&state[t * S + 1u])) - margin) {
                at = atomicAdd(&found, 1u);
            }
        }
        workgroupBarrier();
        if (lane == 0u) {
            base = atomicAdd(&state[t * S + 2u], atomicLoad(&found));
        }
        workgroupBarrier();
        if (at != 0xffffffffu && base + at < MOST) {
            list[t * MOST + base + at] = r; // past MOST, counted only: the row goes whole
        }
        workgroupBarrier();
    }
}
"#;

/// Into RAM: each position's count and its listed rows' (row, logit) pairs, or where it has more
/// than MOST, DENSE and its whole row (dispatch (FEW_GROUPS, positions at most, 1)).
const OUT: &str = r#"
override ROWS: u32;
const G = FEW_GROUPSu;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> list: array<u32>;
@group(0) @binding(4) var<storage, read_write> few: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let t = group.y;
    if (t >= pp.count) {
        return;
    }
    let n = atomicLoad(&state[t * S + 2u]);
    let pairs = 16u + t * MOST * 2u;
    let dense = 16u + ROOMu * MOST * 2u + t * ROWS;
    if (n <= MOST) {
        for (var i = group.x * 64u + lane; i < n; i += G * 64u) {
            let r = list[t * MOST + i];
            few[pairs + 2u * i] = r;
            few[pairs + 2u * i + 1u] = bitcast<u32>(y[t * ROWS + r]);
        }
    } else {
        for (var i = group.x * 64u + lane; i < ROWS; i += G * 64u) {
            few[dense + i] = bitcast<u32>(y[t * ROWS + i]);
        }
    }
    if (group.x == 0u && lane == 0u) {
        few[t] = select(DENSE, n, n <= MOST);
    }
}
"#;

pub fn few_prep() -> String {
    [POS, FEW_COMMON, PREP].concat()
}

pub fn few_max() -> String {
    [POS, FEW_COMMON, MAX].concat()
}

pub fn few_hist() -> String {
    [POS, FEW_COMMON, HIST].concat()
}

pub fn few_threshold() -> String {
    [POS, FEW_COMMON, THRESHOLD].concat()
}

pub fn few_pick() -> String {
    [POS, FEW_COMMON, PICK].concat()
}

/// `room`: the positions a run has at most, 16 of them at most.
pub fn few_out(room: usize) -> String {
    [POS, FEW_COMMON, &OUT.replace("FEW_GROUPSu", &format!("{FEW_GROUPS}u")).replace("ROOMu", &format!("{room}u"))].concat()
}
