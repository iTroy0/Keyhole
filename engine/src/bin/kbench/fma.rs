//! What a cycle of a SIMD does (`kbench fma [CASE ...]`): kernels of a loop in registers alone, a workgroup of 512 threads, the
//! operations of a product's inner loop in turns: `S` sums each taking an input the same in every thread times a weight of the
//! thread's own, and the operations that make such a weight from a packed word. Cycles a SIMD (of 32 lanes, 160 of them, at the
//! card's 2,245 MHz) spends on an operation of a subgroup of 64.
use keyhole_engine::gpu::Gpu;

/// A kernel: `head` before the loop, `body` in it, `ops` operations a turn.
struct Case {
    name: String,
    head: String,
    body: String,
    tail: String,
    ops: usize,
}

const FRAME: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;

@compute @workgroup_size(512)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let zero = u32(x[63].w);
HEAD
    for (var i = 0u; i < 512u; i++) {
BODY
    }
    var all = 0.0;
TAIL
    out[(group.x * 512u + lane) % 1048576u] = all;
}
"#;

fn sums(s: usize, w: usize, by_weight: bool) -> Case {
    let mut head = String::new();
    (0..w).for_each(|j| head += &format!("    let w{j} = f32(lane + {j}u) * 1e-9;\n"));
    (0..s).for_each(|t| head += &format!("    var s{t} = f32(lane) + {t}.0;\n    let x{t} = x[{t}];\n"));
    let one = |t: usize, j: usize| format!("        s{t} = fma(x{t}[{}], w{j}, s{t});\n", j % 4);
    let body = match by_weight {
        true => (0..w).flat_map(|j| (0..s).map(move |t| (t, j))).map(|(t, j)| one(t, j)).collect(),
        false => (0..s).flat_map(|t| (0..w).map(move |j| (t, j))).map(|(t, j)| one(t, j)).collect(),
    };
    Case { name: format!("{s} sums, {w} weights, {}", if by_weight { "a weight for all the sums" } else { "a sum's weights in turn" }), head, body, tail: (0..s).map(|t| format!("    all += s{t};\n")).collect(), ops: s * w }
}

/// `count` chains of an operation, each on its own register: `line(k)` gives chain k's.
fn chains(name: &str, count: usize, float: bool, line: impl Fn(usize) -> String) -> Case {
    let head = (0..count).map(|k| if float { format!("    var a{k} = f32(lane) + {k}.5;\n") } else { format!("    var a{k} = lane * {}u + {k}u;\n", 2 * k + 3) }).collect::<String>() + "    let wx = f32(lane) * 1e-3;\n    let ux = lane * 77u;\n    let su = bitcast<u32>(x[2].y);\n";
    Case { name: name.to_string(), head, body: (0..2).flat_map(|_| 0..count).map(|k| format!("        {}\n", line(k))).collect(), tail: (0..count).map(|k| if float { format!("    all += a{k};\n") } else { format!("    all += f32(a{k});\n") }).collect(), ops: 2 * count }
}

pub fn run(asked: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let out = gpu.storage(4 << 20);
    let inp = gpu.weights(&(0..1024u32).flat_map(|i| (if i == 255 { 0.0f32 } else { 1.0 + i as f32 * 1e-6 }).to_le_bytes()).collect::<Vec<u8>>());
    let mut cases = vec![];
    for (s, w) in [(8, 1), (16, 1), (8, 4), (16, 4), (20, 4)] {
        cases.push(sums(s, w, true));
        if w > 1 {
            cases.push(sums(s, w, false));
        }
    }
    cases.push(chains("fma, three of the thread's own", 16, true, |k| format!("a{k} = fma(a{k}, wx, a{});", (k + 5) % 16)));
    cases.push(chains("fma, own times own plus the sum", 16, true, |k| format!("a{k} = fma(a{}, wx, a{k});", (k + 5) % 16)));
    cases.push(chains("add f32", 16, true, |k| format!("a{k} = a{k} + a{};", (k + 5) % 16)));
    cases.push(chains("and", 16, false, |k| format!("a{k} = a{k} & (a{} | su);", (k + 5) % 16)));
    cases.push(chains("shift right", 16, false, |k| format!("a{k} = (a{} >> (su & 31u));", (k + 5) % 16)));
    cases.push(chains("bit field", 16, false, |k| format!("a{k} = extractBits(a{}, su & 7u, 30u);", (k + 5) % 16)));
    cases.push(chains("byte to float and back by bits", 16, false, |k| format!("a{k} = bitcast<u32>(f32((a{} >> 8u) & 255u));", (k + 5) % 16)));
    cases.push(chains("u32 to f32 by bits", 16, false, |k| format!("a{k} = bitcast<u32>(f32(a{}));", (k + 5) % 16)));
    println!("{}: cycles a SIMD spends on an operation of 64 threads (at 2,245 MHz)", gpu.name);
    let pool = gpu.stamps(2);
    let groups = 4096u32;
    for c in cases.iter().filter(|c| asked.is_empty() || asked.iter().any(|a| c.name.contains(a.as_str()))) {
        let source = FRAME.replace("HEAD\n", &c.head).replace("BODY\n", &c.body).replace("TAIL\n", &c.tail);
        if let Some(dir) = std::env::var_os("KBENCH_FMA_DIR") {
            std::fs::write(std::path::Path::new(&dir).join(format!("{}.wgsl", c.name.replace([' ', ','], "_"))), &source).unwrap();
        }
        let mut line = String::new();
        for wave in [64u32, 32] {
            let kernel = keyhole_engine::reel::in_subgroups_of(wave, || gpu.kernel(&source, &[]));
            let bind = gpu.bind(&kernel, &[&out, &inp]);
            let mut best = f64::MAX;
            for _ in 0..4 {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                gpu.stamp(&mut enc, pool, 0, Some(2));
                crate::kq::pass(&mut enc, &[(&kernel, &bind, (groups, 1, 1))]);
                gpu.stamp(&mut enc, pool, 1, None);
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                let at = gpu.stamped(pool, 2);
                best = best.min((at[1] - at[0]) as f64 / 1e9);
            }
            // SIMD cycles in all, over the operations of all subgroups of 64.
            let ops = groups as f64 * 512.0 / 64.0 * 512.0 * c.ops as f64;
            line += &format!("  subgroups of {wave}: {:>5.2}", best * 2.245e9 * 160.0 / ops);
        }
        println!("  {:<56}{line}", c.name);
    }
}
