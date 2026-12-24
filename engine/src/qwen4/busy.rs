//! The card kept busy while a prompt's piece waits for the CPU's experts (`Busy`).

use super::*;

/// The card kept busy while it waits for the CPU. A piece of a prompt computes its VRAM experts on
/// the GPU and the rest on the CPU, and the GPU then waits for the CPU's sum before the next layer:
/// 12 to 13 ms of a layer of 42 for a lone piece of 757 positions where VRAM holds what a context of
/// 262,144 leaves it. An idle card slows its clock, and the next layer's kernels up to the picks
/// then run slower (a linear layer's products 33.5 ms warm and 47.0 after 100 ms idle,
/// `results/writing.md`): that piece took 21.7 ms a layer up to its picks, where a pair's piece
/// of 1,024 took 15. So one workgroup waits on the GPU, behind the piece's VRAM experts, for the
/// CPU's word in RAM (`Gpu::host_word`, memory neither caches) that the CPU writes once its experts
/// are done, or until POLLS looks (some 2.4 µs each where the cache warm-up's watcher counted them,
/// 63 in a wait of some 150 µs: some 0.16 s, far below the 2 s after which Windows takes a busy card
/// for a hung one); the next layer is submitted after that. The piece's halves of
/// 378 positions then took 5.7 ms up to their picks for 10.4 without it. It writes nothing that a
/// kernel computes with: every bit is the same. Only a piece of BUSY_FROM positions or more (or of
/// a piece that long, `Part::whole`) has it: in a short piece's layer the card waits a fraction of
/// a millisecond, and its halves of 20 took 3.2 ms a layer with it for 3.1 without. KEYHOLE_BUSY=0:
/// not made.
pub(super) struct Busy {
    pipe: ComputePipeline,
    bind: BindGroup,
    want: Buffer,   // the word the CPU will have written once the wait is over
    word: *mut u32, // the CPU's word in RAM: the last wait that is over
    waits: u32,
}

/// The least piece whose card is kept busy (`Busy`).
pub(super) const BUSY_FROM: usize = 128;

const BUSY: &str = "
const POLLS = 65536u;
@group(0) @binding(0) var<storage, read_write> word: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> want: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        let over = atomicLoad(&want[0]);
        var polls = 0u;
        loop {
            if (atomicLoad(&word[0]) >= over || polls >= POLLS) {
                break;
            }
            polls++;
        }
    }
}
";

impl Busy {
    pub(super) fn new(gpu: &Gpu) -> Option<Busy> {
        if std::env::var("KEYHOLE_BUSY").is_ok_and(|v| v == "0") {
            return None;
        }
        // In memory the GPU caches, the kernel may keep seeing the word as it first read it (as the
        // cache warm-up's watcher did, `WarmUp`) and wait out its POLLS while the next layer waits.
        if !gpu.uncached {
            println!("  a prompt's pieces do not keep the GPU busy while they wait for the CPU: it has no memory it does not cache (VK_AMD_device_coherent_memory)");
            return None;
        }
        let pipe = gpu.kernel(BUSY, &[]);
        let (word_buffer, word) = gpu.host_word(256);
        // Safety: the word is the host buffer's first 4 bytes, mapped for the program's life.
        let word = word as *mut u32;
        unsafe { word.write_volatile(0) };
        let want = gpu.storage(16);
        let bind = gpu.bind(&pipe, &[&word_buffer, &want]);
        Some(Busy { pipe, bind, want, word, waits: 0 })
    }

    /// The card busy from here in its queue until `end`.
    pub(super) fn begin(&mut self, gpu: &Gpu) {
        self.waits += 1;
        gpu.queue.write_buffer(&self.want, 0, &self.waits.to_le_bytes());
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        gpu.submit([enc.finish()]);
    }

    /// The wait is over: the kernel `begin` submitted stops.
    pub(super) fn end(&self) {
        // Safety: `word` is mapped for the program's life; the GPU only reads it.
        unsafe { self.word.write_volatile(self.waits) };
    }
}

impl Qwen4 {
    /// The card kept busy from here in its queue until `busy_end` (`Busy`). Only where nothing
    /// else is submitted before `busy_end`, and the CPU waits for nothing the GPU does after it:
    /// what came after it in the queue could wait for it.
    pub(super) fn busy_begin(&mut self) {
        if let Some(busy) = &mut self.busy {
            busy.begin(&self.gpu);
        }
    }

    /// The card's wait is over (`busy_begin`); nothing if none is under way.
    pub(super) fn busy_end(&self) {
        if let Some(busy) = &self.busy {
            busy.end();
        }
    }
}
