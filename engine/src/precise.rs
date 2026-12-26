//! A kernel's text to a kernel whose driver may not change its sums: SPIR-V made here from the WGSL, with every operation on
//! floats marked `NoContraction`. A driver may otherwise merge a product and a sum into one rounding, or regroup a chain
//! of them, as it likes; marked, each operation is made and rounded as written, and a fused multiply-add stays one. And
//! where the device can, the kernel keeps numbers below 1.2e-38 (denormals), as the CPU does: left to itself an RX 7900 GRE's
//! driver takes them for 0.
//!
//! A device that takes no SPIR-V from the engine gets the WGSL as it is, and the last bits are then its driver's.
//!
//! Where the driver computes a function's arrays wrong that a loop's counter indexes (an RX 9070 XT's, `crate::unroll`), the loops are written
//! out first. So no kernel here may index an array or a vector of a function by the counter of a loop that cannot be written out: one that
//! breaks off, or whose count only the run knows. A test holds every kernel of the model to it.

use crate::gpu::Gpu;
use crate::nemo_kernels::Access;
use std::collections::HashMap;

/// SPIR-V's numbers: its operations that are looked for or written here, the decoration, and the operations it is for.
const OP_EXTENSION: u32 = 10;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_DECORATE: u32 = 71;
const DENORM_PRESERVE: [u32; 2] = [4464, 4459]; // the capability and the execution mode
const NO_CONTRACTION: u32 = 42;
const FMA: u32 = 50; // of the extended instructions GLSL.std.450
const FLOATS: [u32; 7] = [127, 129, 131, 133, 136, 142, 148]; // negate, add, subtract, multiply, divide, vector times scalar, dot

/// The words of `source`'s kernel (entry point `main`) with the values of its overrides; with `denormals` it keeps numbers
/// below 1.2e-38. The memory a workgroup shares is not zeroed: a kernel writes what it reads there.
pub fn spirv(source: &str, constants: &[(&str, f64)], denormals: bool) -> Result<Vec<u32>, String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).map_err(|e| e.emit_to_string(source))?;
    let constants: HashMap<String, f64> = constants.iter().map(|&(k, v)| (k.to_string(), v)).collect();
    let (module, info) = naga::back::pipeline_constants::process_overrides(&module, &info, &constants).map_err(|e| e.to_string())?;
    use naga::proc::BoundsCheckPolicy::Unchecked;
    let options = naga::back::spv::Options {
        lang_version: (1, 3),
        flags: naga::back::spv::WriterFlags::empty(),
        bounds_check_policies: naga::proc::BoundsCheckPolicies { index: Unchecked, buffer: Unchecked, image_load: Unchecked, binding_array: Unchecked },
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None,
        ..Default::default()
    };
    let stage = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&stage)).map_err(|e| e.to_string())?;
    Ok(marked(if denormals { with_denormals(words) } else { words }))
}

/// The instructions of a module: where each begins, its operation's number and its length in words.
fn instructions(words: &[u32]) -> impl Iterator<Item = (usize, u32, usize)> + '_ {
    let mut at = 5; // behind the header
    std::iter::from_fn(move || {
        let word = *words.get(at)?;
        let (begin, length) = (at, (word >> 16) as usize);
        at += length.max(1);
        Some((begin, word & 0xffff, length))
    })
}

/// The module with every operation on floats decorated.
fn marked(words: Vec<u32>) -> Vec<u32> {
    let results: Vec<u32> = instructions(&words)
        .filter(|&(at, op, _)| FLOATS.contains(&op) || op == OP_EXT_INST && words[at + 4] == FMA)
        .map(|(at, ..)| words[at + 2])
        .collect();
    // Decorations stand behind the names and before the first type (operations 19 to 39).
    let types = instructions(&words).find(|&(_, op, _)| (19..=39).contains(&op)).map_or(words.len(), |(at, ..)| at);
    let mut out = Vec::with_capacity(words.len() + 3 * results.len());
    out.extend_from_slice(&words[..types]);
    for id in results {
        out.extend([3 << 16 | OP_DECORATE, id, NO_CONTRACTION]);
    }
    out.extend_from_slice(&words[types..]);
    out
}

/// The module with the execution mode that keeps denormals of 32 bits (SPV_KHR_float_controls).
fn with_denormals(words: Vec<u32>) -> Vec<u32> {
    let find = |wanted: &[u32]| instructions(&words).find(|(_, op, _)| wanted.contains(op)).expect("every module has it").0;
    let (imports, modes) = (find(&[OP_EXT_INST_IMPORT, OP_MEMORY_MODEL]), find(&[OP_EXECUTION_MODE]));
    let entry = words[find(&[OP_ENTRY_POINT]) + 2];
    let name: Vec<u32> = b"SPV_KHR_float_controls\0\0".chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut out = words[..5].to_vec();
    out.extend([2 << 16 | OP_CAPABILITY, DENORM_PRESERVE[0]]);
    out.extend_from_slice(&words[5..imports]);
    out.push((1 + name.len() as u32) << 16 | OP_EXTENSION);
    out.extend(name);
    out.extend_from_slice(&words[imports..modes]);
    out.extend([4 << 16 | OP_EXECUTION_MODE, entry, DENORM_PRESERVE[1], 32]);
    out.extend_from_slice(&words[modes..]);
    out
}

/// The kernel on the device, its bindings those of `access` in their order.
pub fn kernel(gpu: &Gpu, source: &str, constants: &[(&str, f64)], access: &[Access]) -> wgpu::ComputePipeline {
    if !gpu.device.features().contains(wgpu::Features::SPIRV_SHADER_PASSTHROUGH) {
        return gpu.kernel(source, constants);
    }
    let written_out = gpu.unrolled.then(|| crate::unroll::unroll(source, constants));
    let words = spirv(written_out.as_deref().unwrap_or(source), constants, gpu.keeps_denormals()).unwrap_or_else(|e| panic!("a kernel of this engine: {e}"));
    gpu.spirv_kernel_reading(&words, &access.iter().map(|a| match a {
        Access::Uniform => wgpu::BufferBindingType::Uniform,
        a => wgpu::BufferBindingType::Storage { read_only: *a == Access::Read },
    }).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::plan::{Kernels, Sizes};
    use crate::nemo::shape::Shape;
    use crate::nemo_kernels::by_expert;
    use crate::nemo_kernels::products::{self, End, Weights};
    use crate::unroll::unroll;

    /// Where a text indexes an array or a vector of a function, not of a buffer or of a workgroup, by something that a variable of the
    /// function says, as a loop's counter is one: the pieces of text, or the function that does it with a number that it is handed.
    fn by_a_variable(text: &str) -> Vec<String> {
        use naga::{AddressSpace, Block, Expression as E, Function, Handle, Statement as S, TypeInner};
        type Calls<'a> = Vec<(Handle<Function>, &'a [Handle<E>])>;
        let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
        /// Whether a variable is in it; `handed` gets the places of the function's own arguments that are.
        fn varies(all: &naga::Arena<E>, e: Handle<E>, handed: &mut Vec<usize>) -> bool {
            let of: Vec<Handle<E>> = match &all[e] {
                E::LocalVariable(_) => return true,
                E::FunctionArgument(i) => {
                    handed.push(*i as usize);
                    return false;
                }
                E::Load { pointer } => vec![*pointer],
                E::Binary { left, right, .. } => vec![*left, *right],
                E::Unary { expr, .. } | E::As { expr, .. } | E::Splat { value: expr, .. } | E::Swizzle { vector: expr, .. } | E::AccessIndex { base: expr, .. } => vec![*expr],
                E::Access { base, index } => vec![*base, *index],
                E::Select { condition, accept, reject } => vec![*condition, *accept, *reject],
                E::Math { arg, arg1, arg2, arg3, .. } => [Some(*arg), *arg1, *arg2, *arg3].into_iter().flatten().collect(),
                E::Compose { components, .. } => components.clone(),
                _ => return false,
            };
            of.into_iter().fold(false, |any, e| varies(all, e, handed) | any)
        }
        /// Whether it was just read from a buffer.
        fn read(all: &naga::Arena<E>, e: Handle<E>) -> bool {
            match &all[e] {
                E::GlobalVariable(_) => true,
                E::Load { pointer: e } | E::Access { base: e, .. } | E::AccessIndex { base: e, .. } | E::Swizzle { vector: e, .. } | E::Math { arg: e, arg1: None, .. } => read(all, *e),
                E::Select { accept, reject, .. } => read(all, *accept) && read(all, *reject),
                _ => false,
            }
        }
        fn calls<'a>(block: &'a Block, into: &mut Calls<'a>) {
            for s in block.iter() {
                match s {
                    S::Call { function, arguments, .. } => into.push((*function, arguments)),
                    S::Block(b) => calls(b, into),
                    S::If { accept, reject, .. } => [accept, reject].into_iter().for_each(|b| calls(b, into)),
                    S::Loop { body, continuing, .. } => [body, continuing].into_iter().for_each(|b| calls(b, into)),
                    S::Switch { cases, .. } => cases.iter().for_each(|c| calls(&c.body, into)),
                    _ => (),
                }
            }
        }
        // A function stands behind those that it calls. Of each the places of the arguments that index something of its own.
        let (mut index, mut found) = (std::collections::HashMap::<Handle<Function>, Vec<usize>>::new(), vec![]);
        let functions = module.functions.iter().map(|(h, f)| (Some(h), f, &info[h]));
        for (h, f, known) in functions.chain(module.entry_points.iter().enumerate().map(|(i, e)| (None, &e.function, info.get_entry_point(i)))) {
            let own = |base: Handle<E>| match known[base].ty.inner_with(&module.types) {
                TypeInner::Pointer { space, .. } | TypeInner::ValuePointer { space, .. } => matches!(space, AddressSpace::Function | AddressSpace::Private),
                _ => true,
            };
            let (mut called, mut handed) = (vec![], vec![]);
            calls(&f.body, &mut called);
            for (at, e) in f.expressions.iter() {
                let mut by = vec![];
                match e {
                    E::Access { base, index } if own(*base) => {
                        if varies(&f.expressions, *index, &mut by) {
                            found.push(f.expressions.get_span(at).to_range().map_or("an index", |of| &text[of]).to_string());
                        }
                        // A decode step picks a number out of a word or a vec4 that it has just read by the unit it is handed. Qwen4's do too,
                        // whose tests passed on such a card with their loops written out (results/cards.md).
                        if !read(&f.expressions, *base) {
                            handed.extend(by);
                        }
                    }
                    _ => (),
                }
            }
            for (to, arguments) in &called {
                for &i in &index[to] {
                    if varies(&f.expressions, arguments[i], &mut handed) {
                        found.push(module.functions[*to].name.clone().unwrap_or_default());
                    }
                }
            }
            // Of a struct or an array that is handed over the numbers in it are data; the entry point is handed a thread's number.
            handed.retain(|&i| matches!(module.types[f.arguments[i].ty].inner, TypeInner::Scalar(_)));
            h.map(|h| index.insert(h, handed));
        }
        found
    }

    /// What `by_a_variable` finds, and what a loop written out no longer is.
    #[test]
    fn an_index_by_a_loops_counter_is_found() {
        let of = |body: &str| format!("@group(0) @binding(0) var<storage, read_write> v: array<vec4<f32>>;\nvar<workgroup> w: array<f32, 8>;\n@compute @workgroup_size(8)\nfn main(@builtin(local_invocation_index) l: u32) {{\n    var a: array<f32, 3>;\n    var x = v[l];\n{body}    v[l] = x * a[1] * w[l];\n}}\n");
        let (plain, breaks) = ("    for (var i = 0u; i < 3u; i++) { a[i] = v[i].x; }\n", "    for (var i = 0u; i < 3u; i++) { if (i > l) { break; } a[i] = 1.0; }\n");
        assert_eq!((by_a_variable(&of(plain)), by_a_variable(&unroll(&of(plain), &[]))), (vec!["a[i]".to_string()], vec![]));
        assert_eq!(by_a_variable(&unroll(&of(breaks), &[])), ["a[i]"], "no loop that breaks off is written out");
        assert_eq!(by_a_variable(&unroll(&of("    for (var i = 0u; i < 4u; i++) { x[i] = 1.0; }\n"), &[])), ["x[i]"], "nor one for a vector's sake");
        assert_eq!(by_a_variable(&of("    for (var i = 0u; i < 8u; i++) { w[i] = v[i][l % 4u]; }\n    x[l % 4u] = 1.0;\n")), Vec::<String>::new());
        // Through a function that calls another.
        let through = |body: &str| format!("fn part(x: vec4<f32>, i: u32) -> f32 {{\n    return x[i / 2u];\n}}\nfn twice(x: vec4<f32>, i: u32) -> f32 {{\n    return 2.0 * part(x, i);\n}}\n{}", of(body));
        assert_eq!(by_a_variable(&through("    for (var i = 0u; i < 4u; i++) { w[i] = twice(x, i); }\n")), ["twice"]);
        assert_eq!(by_a_variable(&through("    for (var i = 0u; i < 3u; i++) { a[i] = twice(x, l % 4u) + twice(x, 1u); }\n")), ["a[i]"]);
    }

    /// Every kernel of the model in files of any packings, for runs of every length, with its loops written out.
    #[test]
    fn no_kernel_indexes_an_array_by_a_loops_counter() {
        let shape = crate::nemo::tiny::mixed(Shape { head: true, ..Shape::nano() });
        let sizes = Sizes { ctx: 131_072, rows: 1024, long: 4096, long_from: 128, scratch: 48, direct: true, round: 64, chunk: 128, logits: 16, experts: vec![], floats: Weights::Bf16, shapes: Default::default(), list: 1 << 16, seen: 2048, record: false };
        let mut all = Kernels::of(&shape, &sizes).list;
        all.extend(Kernels::of(&Shape { head: true, ..Shape::nano() }, &sizes).list);
        // And the shapes that a card's tune may name.
        for weights in [&products::made::ALL[..], &products::made::PACKED].concat() {
            all.extend(["1x1", "8x4", "4x8", "m4", "m8a", "m16", "m16a", "8t1x1", "2t2x2", "1t4x3"].map(|s| products::product(weights, 1024, 3072, End::Phi, s.parse().unwrap())));
            all.extend([by_expert::up(shape.moe, [weights; 2], by_expert::SHAPE), by_expert::down(shape.moe, [weights; 2], by_expert::SHAPE)]);
        }
        // And those that see pictures.
        all.extend(crate::pixtral::encoder::kernels_of(&crate::pixtral::file::Sizes { width: 1024, heads: 16, hidden: 4096, out: 3072, blocks: 24, longest: 1540, eps: 1e-5, base: 1e4, mean: [0.5; 3], std: [0.5; 3] }));
        let mut seen = std::collections::HashSet::new();
        for k in all.iter().filter(|k| seen.insert(&k.name)) {
            assert_eq!(by_a_variable(&unroll(&k.text, &k.constants)), Vec::<String>::new(), "{}", k.name);
        }
        assert!(seen.len() > 100, "{}", seen.len());
    }

    #[test]
    fn every_operation_on_floats_is_marked() {
        let source = format!(
            "{}\n@group(0) @binding(0) var<storage, read_write> v: array<f32>;\n@compute @workgroup_size(1)\nfn main() {{ v[0] = softplus_(phi_(silu_(rsqrt_(v[1])))) - v[2] / v[3]; }}",
            crate::functions::wgsl()
        );
        let words = spirv(&source, &[], true).unwrap();
        let floats = instructions(&words).filter(|&(at, op, _)| FLOATS.contains(&op) || op == OP_EXT_INST && words[at + 4] == FMA).count();
        let marks = instructions(&words).filter(|&(at, op, length)| op == OP_DECORATE && length == 3 && words[at + 2] == NO_CONTRACTION).count();
        assert!(floats > 40, "{floats}");
        assert_eq!(floats, marks);
    }
}
