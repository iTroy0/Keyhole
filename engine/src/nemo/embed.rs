//! The embedding's rows, read from the drive as tokens need them: whole, the table would take the RAM of 255 experts. The
//! rows read last stay in RAM, as the file stores them. And `Pages`, by which the load reads the file too.

use crate::gguf::{self, BF16};
use std::collections::HashMap;
use std::fs::File;
use std::io;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::sync::Mutex;
#[cfg(target_os = "linux")]
use crate::store::SeekReadExt as _;

const PAGE: usize = 4096;

/// A page of the file, aligned as reads past the system's cache need.
#[derive(Clone)]
#[repr(C, align(4096))]
struct Page([u8; PAGE]);

/// Memory for reads past the system's cache, which would otherwise keep a copy of what goes into VRAM or RAM anyway, and slow
/// the experts' reads for as long as a file is open that was read through it (store.rs).
#[derive(Default)]
pub(crate) struct Pages(Vec<Page>);

impl Pages {
    /// `bytes` bytes of the file, which `store::open_unbuffered` opened, from byte `at` on.
    pub(crate) fn read(&mut self, file: &File, at: u64, bytes: usize) -> io::Result<&[u8]> {
        let skew = (at % PAGE as u64) as usize;
        let pages = (skew + bytes).div_ceil(PAGE);
        if self.0.len() < pages {
            self.0.resize(pages, Page([0; PAGE]));
        }
        // Safety: the pages are one allocation of plain bytes, borrowed alone.
        let all = unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr() as *mut u8, pages * PAGE) };
        let got = file.seek_read(all, at - skew as u64)?;
        if got < skew + bytes {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("the file ends {} bytes into the {bytes} at {at}", got.saturating_sub(skew))));
        }
        Ok(&all[skew..][..bytes])
    }
}

/// Rows kept in RAM: 53 MB of the real model's.
const KEPT: usize = 16_384;
/// Rows read at once, each on a handle of its own: Windows makes the reads of one handle wait for each other.
const READERS: usize = 16;

struct Reader {
    file: File,
    pages: Pages,
    /// The rows it read last, one behind another, or why it could not.
    got: io::Result<Vec<u8>>,
}

pub(super) struct Embedding {
    readers: Vec<Mutex<Reader>>,
    /// Where in the file the table begins, its rows, and a row's bytes there.
    at: u64,
    count: usize,
    row: usize,
    /// Whether they are in BF16, not in Q8_0.
    halves: bool,
    /// The rows kept: a token's place; each place's token, whether it was used since the hand last passed it, its bytes.
    place: HashMap<u32, usize>,
    token: Vec<u32>,
    used: Vec<bool>,
    rows: Vec<u8>,
    hand: usize,
    kept: usize,
}

impl Embedding {
    /// Of a table in Q8_0 or BF16.
    pub(super) fn open(table: &gguf::Tensor) -> io::Result<Embedding> {
        let reader = || -> io::Result<_> { Ok(Mutex::new(Reader { file: crate::store::open_unbuffered(&table.file)?, pages: Pages::default(), got: Ok(vec![]) })) };
        let count = table.dims[1] as usize;
        Ok(Embedding { readers: (0..READERS).map(|_| reader()).collect::<io::Result<_>>()?, at: table.offset, count, row: table.bytes() / count, halves: table.typ == BF16, place: HashMap::new(), token: vec![], used: vec![], rows: vec![], hand: 0, kept: KEPT })
    }

    /// The tokens' rows as f32, one behind another, into `out`. An error leaves what is kept as it was.
    pub(super) fn rows(&mut self, tokens: &[u32], out: &mut [u8]) -> io::Result<()> {
        assert!(tokens.iter().all(|&t| (t as usize) < self.count), "a token of the vocabulary");
        let mut fresh: Vec<u32> = tokens.iter().copied().filter(|t| !self.place.contains_key(t)).collect();
        fresh.sort_unstable();
        fresh.dedup();
        let (at, row, some) = (self.at, self.row, &fresh);
        crate::cpu::run(READERS.min(some.len()), &|r| {
            let Reader { file, pages, got } = &mut *self.readers[r].lock().unwrap();
            *got = some.iter().skip(r).step_by(READERS).try_fold(vec![], |mut all, &t| {
                all.extend_from_slice(pages.read(file, at + t as u64 * row as u64, row)?);
                Ok(all)
            });
        });
        let mut read = vec![];
        for reader in &mut self.readers[..READERS.min(fresh.len())] {
            read.push(std::mem::replace(&mut reader.get_mut().unwrap().got, Ok(vec![]))?);
        }
        let of_fresh = |i: usize| &read[i % READERS][i / READERS * row..][..row];
        for (token, out) in tokens.iter().zip(out.chunks_exact_mut(if self.halves { 2 * row } else { row / 34 * 32 * 4 })) {
            let stored = match self.place.get(token) {
                Some(&place) => {
                    self.used[place] = true;
                    &self.rows[place * row..][..row]
                }
                None => of_fresh(fresh.binary_search(token).expect("read above")),
            };
            if self.halves {
                // A number's upper half; the lower one is zero.
                stored.chunks_exact(2).zip(out.chunks_exact_mut(4)).for_each(|(half, out)| out.copy_from_slice(&[0, 0, half[0], half[1]]));
            } else {
                out.copy_from_slice(crate::gpu::bytes(&crate::cpu::q8_row(stored)));
            }
        }
        for (i, &token) in fresh.iter().enumerate() {
            let place = self.room();
            self.place.insert(token, place);
            (self.token[place], self.used[place]) = (token, false);
            self.rows[place * row..][..row].copy_from_slice(of_fresh(i));
        }
        Ok(())
    }

    /// A place for one more row: a new one, or that of the next row not used since the hand passed it.
    fn room(&mut self) -> usize {
        if self.token.len() < self.kept {
            self.token.push(0);
            self.used.push(false);
            self.rows.resize(self.rows.len() + self.row, 0);
            return self.token.len() - 1;
        }
        loop {
            let place = self.hand;
            self.hand = (self.hand + 1) % self.kept;
            if !std::mem::take(&mut self.used[place]) {
                self.place.remove(&self.token[place]);
                return place;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::tiny;
    use crate::sources::testfile::dir;

    #[test]
    fn rows_from_the_file_and_from_ram() {
        let path = dir("nemo-embed").join("small.gguf");
        tiny::write(&path, 6, 3);
        let g = gguf::read(&path).unwrap();
        let table = &g.tensors["token_embd.weight"];
        let whole = std::fs::read(&path).unwrap();
        let want = |t: u32| crate::cpu::q8_row(&whole[table.offset as usize + t as usize * 272..][..272]);
        let mut embed = Embedding::open(table).unwrap();
        embed.kept = 20;
        let mut state = 7u32;
        for turn in 0..60 {
            let tokens: Vec<u32> = (0..1 + turn % 40)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 16) % 64
                })
                .collect();
            let mut out = vec![0; tokens.len() * 1024];
            embed.rows(&tokens, &mut out).unwrap();
            for (t, row) in tokens.iter().zip(out.chunks(1024)) {
                assert_eq!(row, crate::gpu::bytes(&want(*t)), "turn {turn}, token {t}");
            }
            assert!(embed.token.len() <= 20 && embed.place.len() == embed.token.len());
            assert!(embed.place.iter().all(|(t, &p)| embed.token[p] == *t));
        }
        // A file that ends too early: said, and what is kept stays.
        let held = *embed.place.keys().next().unwrap();
        let gone = (0..64).rev().find(|t| !embed.place.contains_key(t)).unwrap();
        std::fs::write(&path, &whole[..table.offset as usize]).unwrap();
        let e = embed.rows(&[held, gone], &mut [0; 2048]).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof);
        embed.rows(&[held, held], &mut [0; 2048]).unwrap();
    }
}
