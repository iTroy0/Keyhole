//! `engine run ... --foresight OUT.bin` (off unless asked for): for lab/foresight.py, which asks
//! whether a small network could name a written token's misses (the picks VRAM does not hold)
//! before the token is run, from what the model has computed already. For every written position
//! it records the experts' input h′ of every layer (the router's input), the picks, and which
//! experts VRAM held when the pass that ran it began.
//!
//! Nothing of the run's own work changes: the command sets the existing `record` (as `verify` does:
//! h′ of every layer copied out where the CPU's part takes it, 126 MB of VRAM for the record's
//! room) once the prompt is read, and between two passes reads the picks (`routed`), h′ (`inputs`)
//! and where each expert is (`Qwen4::vram_held`). Without the flag none of it runs. With it a token
//! costs the copies and the file's writes, so the tok/s of a traced run is not the engine's.
//!
//! A pick counts as a miss when VRAM did not hold its expert as the pass began: a move that lands
//! during the pass counts as VRAM's where the map had it already, so the misses are VRAM's as the
//! host's map saw them, not to the microsecond.
//!
//! OUT.bin, little-endian: b"KHFS", u32 version (1), layers, used, experts, d, the prompt's
//! length; then a record a written position: u32 position, u32 the token run there, u32 the pass
//! it was run in (from 0), u8 [layers * experts / 8] the experts VRAM held as the pass began (bit
//! e % 8 of byte (layer * experts + e) / 8), u16 [layers][used] the picks (best first), f32
//! [layers][d] h′.

use super::*;

pub(super) struct Foresight {
    out: io::BufWriter<File>,
    shape: [usize; 4], // layers, used, experts, d
    passes: u32,
}

impl Foresight {
    pub(super) fn create(path: &Path, m: &Qwen4, prompt: usize) -> io::Result<Foresight> {
        Foresight::with(File::create(path)?, [m.layers, m.used, m.experts, m.d], prompt)
    }

    fn with(file: File, shape: [usize; 4], prompt: usize) -> io::Result<Foresight> {
        assert!(shape[2] % 8 == 0, "a layer's experts in whole bytes of the map");
        let mut out = io::BufWriter::with_capacity(1 << 22, file);
        out.write_all(b"KHFS")?;
        for v in [1, shape[0], shape[1], shape[2], shape[3], prompt] {
            out.write_all(&(v as u32).to_le_bytes())?;
        }
        Ok(Foresight { out, shape, passes: 0 })
    }

    /// The pass just run from position `first` on, which began with VRAM holding `held`
    /// (`Qwen4::vram_held`); `token` gives the token run at a position.
    pub(super) fn pass(&mut self, m: &Qwen4, held: &[u8], first: usize, token: impl Fn(usize) -> u32) -> io::Result<usize> {
        self.rows(held, &m.routed, &m.inputs, first, token)
    }

    /// `pass` of its numbers: the picks [position][layer][used] and h′ [position][layer][d].
    /// Returns the records written.
    fn rows(&mut self, held: &[u8], routed: &[u32], inputs: &[f32], first: usize, token: impl Fn(usize) -> u32) -> io::Result<usize> {
        let [layers, used, experts, d] = self.shape;
        let count = routed.len() / (layers * used);
        assert_eq!(held.len(), layers * experts / 8, "--foresight: the map of VRAM's experts");
        assert_eq!(inputs.len(), count * layers * d, "--foresight: h′ of every position the pass kept (`record`)");
        for t in 0..count {
            for v in [first + t, token(first + t) as usize, self.passes as usize] {
                self.out.write_all(&(v as u32).to_le_bytes())?;
            }
            self.out.write_all(held)?;
            let picks: Vec<u8> = routed[t * layers * used..][..layers * used].iter().flat_map(|&e| (e as u16).to_le_bytes()).collect();
            self.out.write_all(&picks)?;
            self.out.write_all(bytes(&inputs[t * layers * d..][..layers * d]))?;
        }
        self.passes += 1;
        Ok(count)
    }

    pub(super) fn finish(mut self) -> io::Result<()> {
        self.out.flush()
    }
}

impl Qwen4 {
    /// Which experts VRAM holds now (`slot`), a bit each: bit e % 8 of byte (layer * experts + e) / 8.
    pub(super) fn vram_held(&self) -> Vec<u8> {
        let mut held = vec![0u8; self.slot.len().div_ceil(8)];
        for (i, _) in self.slot.iter().enumerate().filter(|(_, &s)| s != NONE) {
            held[i / 8] |= 1 << (i % 8);
        }
        held
    }
}

#[cfg(test)]
mod tests {
    use super::Foresight;

    /// A file of two passes in the layout lab/foresight.py reads (its `--self-check FILE` reads
    /// this one back: KEYHOLE_FORESIGHT_TEST=FILE keeps it). CPU only.
    #[test]
    fn two_passes_are_written_as_the_lab_reads_them() {
        let (layers, used, experts, d) = (3usize, 2usize, 16usize, 4usize);
        let path = std::env::var_os("KEYHOLE_FORESIGHT_TEST").map_or_else(|| std::env::temp_dir().join("keyhole-foresight-test.bin"), Into::into);
        let mut f = Foresight::with(std::fs::File::create(&path).unwrap(), [layers, used, experts, d], 5).unwrap();
        let held = [0b0000_0101u8, 0, 0xff, 0, 0, 0x80];
        // Pass 0: one position (5); pass 1: two (6, 7). Pick e of layer l at position p: (p + l + k) % experts; h′ = p + l + i / 10.
        for (first, count) in [(5usize, 1usize), (6, 2)] {
            let routed: Vec<u32> = (0..count).flat_map(|t| (0..layers).flat_map(move |l| (0..used).map(move |k| ((first + t + l + k) % experts) as u32))).collect();
            let inputs: Vec<f32> = (0..count).flat_map(|t| (0..layers).flat_map(move |l| (0..d).map(move |i| (first + t + l) as f32 + i as f32 / 10.0))).collect();
            assert_eq!(f.rows(&held, &routed, &inputs, first, |p| 1000 + p as u32).unwrap(), count);
        }
        f.finish().unwrap();
        let file = std::fs::read(&path).unwrap();
        let record = 12 + layers * experts / 8 + 2 * layers * used + 4 * layers * d;
        assert_eq!(file.len(), 28 + 3 * record);
        let word = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap());
        assert_eq!((&file[..4], word(4), word(8), word(12), word(16), word(20), word(24)), (&b"KHFS"[..], 1, 3, 2, 16, 4, 5));
        let last = 28 + 2 * record;
        assert_eq!((word(last), word(last + 4), word(last + 8)), (7, 1007, 1));
        assert_eq!(&file[last + 12..last + 18], &held);
        assert_eq!(u16::from_le_bytes(file[last + 18 + 2..last + 18 + 4].try_into().unwrap()), 8, "position 7, layer 0, second pick");
        let h = last + 18 + 2 * layers * used;
        assert_eq!(f32::from_le_bytes(file[h + 4..h + 8].try_into().unwrap()), 7.1);
        if std::env::var_os("KEYHOLE_FORESIGHT_TEST").is_none() {
            let _ = std::fs::remove_file(&path);
        }
    }
}
