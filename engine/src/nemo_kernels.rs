//! The GPU kernels of NemoChonk-Nano, each beside its twin: the same statements in Rust, on memory laid out as the card's
//! buffers are. A pass (`nemo::plan`) is a list of these kernels with their buffers. The card runs the texts; on the CPU
//! the twins run the same list with the same bits, so that the model, its placement and its server can be proven without a
//! card, and on the card the first kernel that differs can be named.
//!
//! **One order for every sum**, the same for one position and for a thousand, on both processors:
//!
//! - **U**, a row of a matrix times a vector: the elements in units of 32; 32 sums, sum j over the units j, j + 32,
//!   j + 64, ... one after another, a unit's elements in turn, each by `sum = fma(weight, x, sum)`, from +0. Then halves:
//!   sum i + sum (i + 16), then 8, 4, 2, 1. A sum without a unit is +0.
//! - **V**, the sums of a norm or of a softmax over a row: 1,024 sums, sum p over the elements p, p + 1024, ... by
//!   `fma(a, b, sum)` from +0 (a plain sum has b = 1), then halves: 512, 256, ..., 1.
//! - **R**, the sums over the 128 rows of a DeltaProduct head: eight, sum s over the rows 16 s to 16 s + 15 in turn by a
//!   fused multiply-add from +0, then halves: 4, 2, 1.
//! - **C**, a score of the attention or of the indexer: element after element by a fused multiply-add from +0.
//!
//! A halving adds sum i + sum (i + half). Functions are those of `crate::functions`; there is no `dot`, no division and no
//! function of the driver in a kernel (`words_that_must_not_stand` finds them), and `crate::precise` keeps the driver to it.
//!
//! **Rows.** A kernel that serves `count` positions has a row for each in its buffers, row 0 for the first: where a round
//! or a chunk of a run is served, the plan binds the buffers from its first row on, and `Pos::pos` is its first position.
//! Only keys, values and the indexer's keys are bound whole and indexed by position.
//!
//! **Workgroup memory is not zeroed**: a kernel writes what it reads there.

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

pub mod attention; // the attention over the positions read
pub mod by_expert; // the routed experts of a long run
pub mod carry; // what the drafting head takes over from a run to the next
pub mod choice; // which positions the attention reads
pub mod delta; // the Gated DeltaProduct
pub mod experts; // the routed experts that lie in VRAM
pub mod fetch; // weights read ahead
pub mod few; // the logits that a pick can weigh
pub mod indexer; // the indexer: its norm, its keys, its scores
pub mod products; // a matrix times each position's vector
pub mod routed; // the ten picks' outputs added up
pub mod router; // the ten picks
pub mod streams; // the three residual streams: written back, read, normed
pub mod zeros; // the routed experts' last matrix without the hidden values that are 0

/// How a kernel uses a binding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    Uniform,
    Read,
    /// Written, and read where the kernel says so.
    Write,
}

/// What a kernel does, in Rust: its bindings' memory and the dispatch's workgroups.
pub type Twin = Arc<dyn Fn(&Bound, [u32; 3]) + Send + Sync>;

pub struct Kernel {
    /// Tells two texts apart: "product Q8 18528x3072 Plain Row".
    pub name: String,
    /// WGSL, entry point `main`, complete with `POS` and `functions::wgsl`.
    pub text: String,
    /// The text's overrides; most kernels here write their sizes into the text and have none.
    pub constants: Vec<(&'static str, f64)>,
    /// Bindings 0, 1, 2, ... of group 0. Binding 0 is `Pos`.
    pub access: Vec<Access>,
    pub twin: Twin,
}

/// What a kernel is told of the positions it serves (binding 0).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct Pos {
    /// The position of row 0.
    pub pos: u32,
    /// The rows served.
    pub count: u32,
    /// The copy of the state that the DeltaProduct reads, and which it writes: the copy for what stands behind the last row, or
    /// `delta::EACH`.
    pub copy: u32,
    pub to: u32,
}

impl Pos {
    pub fn bytes(&self) -> [u8; 16] {
        let mut bytes = [0; 16];
        for (to, v) in bytes.chunks_exact_mut(4).zip([self.pos, self.count, self.copy, self.to]) {
            to.copy_from_slice(&v.to_le_bytes());
        }
        bytes
    }
}

#[cfg(test)]
#[test]
fn a_pos_lies_as_the_kernels_read_it() {
    use std::mem::{align_of, offset_of, size_of};
    let own = [("pos", offset_of!(Pos, pos)), ("count", offset_of!(Pos, count)), ("copy", offset_of!(Pos, copy)), ("to", offset_of!(Pos, to))].map(|(name, at)| (name.to_string(), at as u32));
    // The products for AMD's matrix units take the same one, each with the struct in a text of its own.
    for text in [POS, crate::mma::index16::QUERIES, crate::mma::rounded::PARTS_SUM] {
        assert_eq!(crate::kernels::laid_out(text, "Pos"), (own.to_vec(), size_of::<Pos>() as u32));
    }
    assert_eq!((size_of::<Pos>(), align_of::<Pos>()), (16, 4));
    let pos = Pos { pos: 262_143, count: 2, copy: 3, to: 4 };
    assert_eq!(pos.bytes(), *[262_143u32, 2, 3, 4].map(u32::to_le_bytes).as_flattened());
}

/// `Pos` in a kernel's text, as `pp`.
pub const POS: &str = "
struct Pos { pos: u32, count: u32, copy: u32, to: u32, }
@group(0) @binding(0) var<uniform> pp: Pos;
";

/// Order V in a kernel of 256 threads: thread l has sums 4 l to 4 l + 3 of 1,024 in a vec4, the sums over a row's elements
/// 4 l + c + 1,024 m. `whole_v(l, own)` halves the threads' sums through workgroup memory, eight at a time, and returns the total to every
/// thread; `whole_v2` does so with two rows' sums at once. A kernel calls one of them, and once: no barrier stands behind the total's reading.
///
/// A driver has a thread wait at a barrier for all loads and stores that it has under way, a buffer's too: what a kernel stores
/// stands better behind this than before it.
pub const WHOLE_V: &str = "
var<workgroup> v_sums: array<vec4<f32>, 512>;

// Sums i, i + far, ... of eight, halved until one is left.
fn v_halved(i: u32, far: u32) -> vec4<f32> {
    let a = v_sums[i];
    let b = v_sums[i + far];
    let c = v_sums[i + 2u * far];
    let d = v_sums[i + 3u * far];
    let e = v_sums[i + 4u * far];
    let f = v_sums[i + 5u * far];
    let g = v_sums[i + 6u * far];
    let h = v_sums[i + 7u * far];
    return add4_(add4_(add4_(a, e), add4_(c, g)), add4_(add4_(b, f), add4_(d, h)));
}

// The last four vec4s from i on.
fn v_last(i: u32) -> f32 {
    let s = add4_(add4_(v_sums[i], v_sums[i + 2u]), add4_(v_sums[i + 1u], v_sums[i + 3u]));
    return add_(add_(s.x, s.z), add_(s.y, s.w));
}

fn whole_v(lane: u32, own: vec4<f32>) -> f32 {
    v_sums[lane] = own;
    workgroupBarrier();
    if (lane < 32u) {
        v_sums[lane] = v_halved(lane, 32u);
    }
    workgroupBarrier();
    if (lane < 4u) {
        v_sums[lane] = v_halved(lane, 4u);
    }
    workgroupBarrier();
    return v_last(0u);
}

fn whole_v2(lane: u32, own: vec4<f32>, other: vec4<f32>) -> vec2<f32> {
    v_sums[lane] = own;
    v_sums[256u + lane] = other;
    workgroupBarrier();
    let row = (lane / 32u) * 256u;
    if (lane < 64u) {
        v_sums[row + lane % 32u] = v_halved(row + lane % 32u, 32u);
    }
    workgroupBarrier();
    if (lane % 32u < 4u && lane < 64u) {
        v_sums[row + lane % 32u] = v_halved(row + lane % 32u, 4u);
    }
    workgroupBarrier();
    return vec2(v_last(0u), v_last(256u));
}
";

/// The slot of an expert that is not in VRAM.
pub const NONE: u32 = u32::MAX;

/// Words of a row of `Buf::Picked` for `used` picks: the experts, the best first; their weights as bits; their slots in VRAM
/// or NONE; then a word that nothing reads where that is an odd number, for four rows are then a multiple of the 32 bytes
/// (`nemo::plan::ALIGN`) at which a chunk of a run may begin.
pub const fn picked_words(used: usize) -> usize {
    (3 * used).next_multiple_of(2)
}

/// Words of a row of `Buf::HostIn`, what the CPU's part of a stage reads: the experts' input, then the row of `Buf::Picked`.
pub const fn host_words(latent: usize, used: usize) -> usize {
    latent + picked_words(used)
}

/// The memory behind a kernel's bindings, in their order, for its twin. The twins' threads share it: what a kernel only
/// reads they all may read, and each writes places of its own.
pub struct Bound<'a> {
    at: Vec<(*mut u8, usize)>,
    memory: PhantomData<&'a mut [u8]>,
}

// Safety: only `f32s_mut` and `u32s_mut` write, and their callers keep two threads from one place.
unsafe impl Send for Bound<'_> {}
unsafe impl Sync for Bound<'_> {}

impl<'a> Bound<'a> {
    /// # Safety
    /// Each pair is memory of so many bytes, aligned to 4, that nothing else touches during `'a`; two bindings may overlap
    /// only where the kernel writes neither.
    pub unsafe fn new(bindings: Vec<(*mut u8, usize)>) -> Bound<'a> {
        assert!(bindings.iter().all(|(at, bytes)| *at as usize % 4 == 0 && bytes % 4 == 0), "words");
        Bound { at: bindings, memory: PhantomData }
    }

    pub fn bindings(&self) -> usize {
        self.at.len()
    }

    /// Binding 0.
    pub fn pos(&self) -> Pos {
        let w = self.u32s(0);
        Pos { pos: w[0], count: w[1], copy: w[2], to: w[3] }
    }

    pub fn bytes(&self, i: usize) -> &[u8] {
        let (at, bytes) = self.at[i];
        // Safety: `new`'s promise.
        unsafe { std::slice::from_raw_parts(at, bytes) }
    }

    pub fn f32s(&self, i: usize) -> &[f32] {
        let (at, bytes) = self.at[i];
        // Safety: `new`'s promise; every pattern of bits is a float.
        unsafe { std::slice::from_raw_parts(at as *const f32, bytes / 4) }
    }

    pub fn u32s(&self, i: usize) -> &[u32] {
        let (at, bytes) = self.at[i];
        // Safety: as `f32s`.
        unsafe { std::slice::from_raw_parts(at as *const u32, bytes / 4) }
    }

    /// Elements `range` of a binding the kernel writes.
    ///
    /// # Safety
    /// No other slice of these elements is alive, in this thread or another.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn f32s_mut(&self, i: usize, range: Range<usize>) -> &mut [f32] {
        let (at, bytes) = self.at[i];
        assert!(range.start <= range.end && range.end <= bytes / 4, "elements {range:?} of binding {i}, which has {}", bytes / 4);
        unsafe { std::slice::from_raw_parts_mut((at as *mut f32).add(range.start), range.len()) }
    }

    /// # Safety
    /// As `f32s_mut`.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn u32s_mut(&self, i: usize, range: Range<usize>) -> &mut [u32] {
        let (at, bytes) = self.at[i];
        assert!(range.start <= range.end && range.end <= bytes / 4, "elements {range:?} of binding {i}, which has {}", bytes / 4);
        unsafe { std::slice::from_raw_parts_mut((at as *mut u32).add(range.start), range.len()) }
    }
}

/// Runs `f` compiled for AVX2 and FMA where the processor has them, else as it is: a twin's loops, whose fused multiply-adds
/// are otherwise a call each. The bits are the same.
pub fn fast<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn with<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        if crate::simd::simd() >= crate::simd::Simd::Avx2 {
            // Safety: the processor has both.
            return unsafe { with(f) };
        }
    }
    f()
}

/// The sum of a[i] * b[i] in order V.
pub fn sum_v(terms: impl Iterator<Item = (f32, f32)>) -> f32 {
    let mut sums = [0f32; 1024];
    for (i, (a, b)) in terms.enumerate() {
        let s = &mut sums[i % 1024];
        *s = a.mul_add(b, *s);
    }
    halve(&mut sums)
}

/// The sum of a[i] * b[i] over the 128 rows of a DeltaProduct head, in order R.
pub fn sum_r(terms: impl Iterator<Item = (f32, f32)>) -> f32 {
    let mut sums = [0f32; 8];
    for (i, (a, b)) in terms.enumerate() {
        let s = &mut sums[i / 16];
        *s = a.mul_add(b, *s);
    }
    halve(&mut sums)
}

/// The sum of a[i] * b[i] in order C.
pub fn sum_c(terms: impl Iterator<Item = (f32, f32)>) -> f32 {
    terms.fold(0.0, |s, (a, b)| a.mul_add(b, s))
}

/// Sums halved until one is left: sum i + sum (i + half). Their number is a power of two.
pub fn halve(sums: &mut [f32]) -> f32 {
    let mut half = sums.len() / 2;
    while half > 0 {
        for i in 0..half {
            sums[i] += sums[i + half];
        }
        half /= 2;
    }
    sums[0]
}

/// What the tests of one kernel need: buffers of its own, its twin and the card.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::gpu::{self, Gpu};

    /// A kernel's bindings with their contents.
    #[derive(Clone, PartialEq, Debug)]
    pub struct Room(pub Vec<Vec<u32>>);

    pub fn floats(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    impl Room {
        /// `pos` as binding 0, then `rest`.
        pub fn new(pos: Pos, rest: impl IntoIterator<Item = Vec<u32>>) -> Room {
            Room([vec![pos.pos, pos.count, pos.copy, pos.to]].into_iter().chain(rest).collect())
        }

        pub fn f32s(&self, i: usize) -> Vec<f32> {
            self.0[i].iter().map(|&v| f32::from_bits(v)).collect()
        }

        /// The kernel's twin on these buffers.
        pub fn twin(&mut self, kernel: &Kernel, groups: [u32; 3]) {
            assert_eq!(kernel.access.len(), self.0.len(), "{}: a buffer for each binding", kernel.name);
            // Safety: vectors of their own, borrowed for this call alone.
            let bound = unsafe { Bound::new(self.0.iter_mut().map(|b| (b.as_mut_ptr() as *mut u8, 4 * b.len())).collect()) };
            (kernel.twin)(&bound, groups);
        }

        /// The kernel itself on copies of these buffers in VRAM, and what they hold then.
        pub fn card(&mut self, gpu: &Gpu, kernel: &Kernel, groups: [u32; 3]) {
            self.compiled(gpu, &crate::precise::kernel(gpu, &kernel.text, &kernel.constants, &kernel.access), kernel, groups);
        }

        /// `card` of a kernel compiled before, for a test that runs it on many rooms.
        pub fn compiled(&mut self, gpu: &Gpu, pipeline: &wgpu::ComputePipeline, kernel: &Kernel, groups: [u32; 3]) {
            let buffers: Vec<wgpu::Buffer> = self
                .0
                .iter()
                .zip(&kernel.access)
                .map(|(words, access)| {
                    let usage = if *access == Access::Uniform { wgpu::BufferUsages::UNIFORM } else { wgpu::BufferUsages::STORAGE };
                    let buffer = gpu.buffer(4 * words.len() as u64, usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
                    gpu.load(&buffer, 0, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
                    buffer
                })
                .collect();
            let bind = gpu.bind(pipeline, &buffers.iter().collect::<Vec<_>>());
            for (i, access) in kernel.access.iter().enumerate() {
                if *access != Access::Write {
                    continue;
                }
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                if i == kernel.access.iter().position(|a| *a == Access::Write).unwrap() {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                }
                let mut out = vec![0f32; self.0[i].len()];
                gpu.finish(encoder, &buffers[i], &gpu.staging(4 * out.len() as u64), &mut out);
                self.0[i] = gpu::bytes(&out).chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            }
        }
    }

    /// Runs `kernel` on the card and its twin on the CPU from the same buffers and compares every word they hold then. Without a
    /// card (KEYHOLE_NO_GPU=1) it returns at once.
    pub fn same_on_the_card(kernel: &Kernel, room: &Room, groups: [u32; 3]) {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (mut twin, mut card) = (room.clone(), room.clone());
        twin.twin(kernel, groups);
        card.card(&gpu, kernel, groups);
        for (i, (t, c)) in twin.0.iter().zip(&card.0).enumerate() {
            let parted: Vec<usize> = (0..t.len()).filter(|&k| t[k] != c[k]).collect();
            if let Some(&k) = parted.first() {
                panic!("{}: {} of {} words of binding {i} differ, the first at {k}: the twin {:08x} ({}), the card {:08x} ({})", kernel.name, parted.len(), t.len(), t[k], f32::from_bits(t[k]), c[k], f32::from_bits(c[k]));
            }
        }
    }

    /// The same for a kernel that leaves pairs of 16-bit floats at binding `at`. Below 2^-14 a driver rounds these as it likes: there they may lie a step of the
    /// least number apart.
    pub fn same_but_near_nothing(kernel: &Kernel, room: &Room, groups: [u32; 3], at: usize) {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (mut twin, mut card) = (room.clone(), room.clone());
        twin.twin(kernel, groups);
        card.card(&gpu, kernel, groups);
        for (i, (twin, card)) in twin.0.iter().zip(&card.0).enumerate() {
            let near = |t: u32, c: u32| t == c || i == at && t & 0x7fff <= 0x400 && t.abs_diff(c) <= 1;
            let parted = (0..twin.len()).find(|&k| ![0, 16].iter().all(|by| near(twin[k] >> by & 0xffff, card[k] >> by & 0xffff)));
            assert!(parted.is_none(), "{}: word {} of binding {i} is {:08x} by the twin, {:08x} on the card", kernel.name, parted.unwrap(), twin[parted.unwrap()], card[parted.unwrap()]);
        }
    }

    /// Numbers of both signs, most of them near `size`, the same for the same seed.
    pub fn numbers(seed: u64, count: usize, size: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 // 0 to 1
        };
        (0..count).map(|_| size * (next() + next() + next() - 1.5) * 2.0).collect()
    }

    /// What must not stand in a kernel's text (this module's documentation): None, or the word found.
    pub fn words_that_must_not_stand(text: &str) -> Option<String> {
        let code: String = text.lines().map(|l| l.split("//").next().unwrap()).collect::<Vec<_>>().join("\n");
        let words = ["dot(", "exp(", "exp2(", "log(", "log2(", "pow(", "tanh(", "sqrt(", "inverseSqrt(", "normalize(", "length(", "mix(", "f16"];
        let found = words.iter().find(|w| code.match_indices(**w).any(|(at, _)| at == 0 || !code.as_bytes()[at - 1].is_ascii_alphanumeric() && code.as_bytes()[at - 1] != b'_'));
        found.map(|w| w.to_string())
    }

    /// What the text itself says of its bindings 0, 1, 2, ...
    pub fn accesses(text: &str) -> Vec<Access> {
        let module = naga::front::wgsl::parse_str(text).map_err(|e| e.emit_to_string(text)).unwrap();
        let mut found: Vec<(u32, Access)> = module
            .global_variables
            .iter()
            .filter_map(|(_, v)| {
                let access = match v.space {
                    naga::AddressSpace::Uniform => Access::Uniform,
                    naga::AddressSpace::Storage { access } if access.contains(naga::StorageAccess::STORE) => Access::Write,
                    naga::AddressSpace::Storage { .. } => Access::Read,
                    _ => return None,
                };
                let at = v.binding.as_ref().expect("a buffer has a place");
                assert_eq!(at.group, 0);
                Some((at.binding, access))
            })
            .collect();
        found.sort_by_key(|f| f.0);
        assert!(found.iter().enumerate().all(|(i, f)| f.0 == i as u32), "bindings 0, 1, 2, ...: {found:?}");
        found.into_iter().map(|f| f.1).collect()
    }

    /// The text makes a kernel, nothing stands in it that must not, and `access` says of each binding what the text does: no barrier
    /// is put behind a kernel for a buffer that it is said only to read (`precise::kernel`), so a wrong word there is a race.
    pub fn text_is_sound(kernel: &Kernel) {
        assert_eq!(accesses(&kernel.text), kernel.access, "{}", kernel.name);
        assert_eq!(words_that_must_not_stand(&kernel.text), None, "{}", kernel.name);
        if let Err(e) = crate::precise::spirv(&kernel.text, &kernel.constants, true) {
            panic!("{}: {e}", kernel.name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_orders_of_sums() {
        // 1 + 2^-24 is 1 in 32 bits, so what a sum comes to says in which order it was made.
        let small = f32::from_bits((127 - 24) << 23);
        let of = |ones: &[usize], n: usize| (0..n).map(|i| (if ones.contains(&i) { 1.0 } else { small }, 1.0)).collect::<Vec<_>>();
        assert_eq!(sum_c(of(&[0], 1025).into_iter()), 1.0, "each small one is lost on its way");
        assert!(sum_v(of(&[0], 2048).into_iter()) > 1.0, "the small ones come together first");
        assert_eq!(sum_r((0..128).map(|i| (i as f32, 1.0))), 8128.0);
        assert_eq!(halve(&mut [1.0, 2.0, 3.0, 4.0]), 10.0);
    }

    #[test]
    fn fast_gives_the_same_bits() {
        let (a, b) = (testing::numbers(1, 5000, 1.0), testing::numbers(2, 5000, 3.0));
        let sum = || sum_v(a.iter().copied().zip(b.iter().copied()));
        assert_eq!(sum().to_bits(), fast(sum).to_bits());
    }

    #[test]
    fn a_word_that_must_not_stand_is_found() {
        assert_eq!(testing::words_that_must_not_stand("let a = exp_(x); // not exp(x)"), None);
        assert_eq!(testing::words_that_must_not_stand("let a = 1.0 + exp(x);").as_deref(), Some("exp("));
    }
}
