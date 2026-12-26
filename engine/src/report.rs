//! What a run did and where its time went: the counters a model keeps as it runs (`Stats`) and the lines the commands print of
//! them (`report`). The app's benchmark reads those lines (`app/bench/lines.mjs`).

/// Seconds per part of the work and where expert reads were served from, summed over `tokens`.
#[derive(Default, Clone)]
pub struct Stats {
    pub tokens: usize,
    pub gpu: f64,         // all but the CPU's experts and the drive: the CPU waits for the GPU's input and picks, or the logits, and encodes meanwhile
    pub ssd: f64,         // reading experts that were not in RAM
    pub cpu_experts: f64, // the CPU's experts, and guessing the next layer's to read ahead; a batch's packing of its moves
    pub from_vram: usize,
    pub from_ram: usize,
    pub from_ssd: usize,
    pub substitutes: usize, // experts the router wanted and did not get, as none of VRAM and RAM held them
    pub late: usize,        // experts held, but still on their way from the SSD when the CPU needed them
    pub moves: usize,       // experts moved into VRAM
}

/// The speed of what `s` counts, and where its time went.
pub fn report(what: &str, s: &Stats, seconds: f64) {
    let reads = (s.from_vram + s.from_ram + s.from_ssd).max(1) as f64;
    let per = |v: f64| v / s.tokens.max(1) as f64;
    println!("{what}: {} tokens in {seconds:.1} s = {:.2} tok/s", s.tokens, s.tokens as f64 / seconds);
    println!("  expert reads: VRAM {:.1}%, RAM {:.1}%, SSD {:.1}%", 100.0 * s.from_vram as f64 / reads, 100.0 * s.from_ram as f64 / reads, 100.0 * s.from_ssd as f64 / reads);
    println!("  ms per token: GPU and hand-offs {:.1}, SSD {:.1}, CPU experts {:.1}", 1e3 * per(s.gpu), 1e3 * per(s.ssd), 1e3 * per(s.cpu_experts));
    println!("  per token: {:.1} picks of experts read from the SSD, {:.2} waited for while on their way", per(s.from_ssd as f64), per(s.late as f64));
    if s.substitutes > 0 {
        println!("  per token: {:.1} picks wanted and not held ({:.1}% of picks)", per(s.substitutes as f64), 100.0 * s.substitutes as f64 / reads);
    }
    if s.moves > 0 {
        println!("  {} experts moved into VRAM", s.moves);
    }
}
