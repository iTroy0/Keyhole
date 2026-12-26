//! The picture file: what its header says of the encoder and where its weights lie, and their reading. The weights stay on the
//! drive: for each pass over the file its blocks are read one behind another, each as the one stretch of bytes that it is there,
//! which is also how the kernels read it.

use super::size::{MERGE, NUMBERS, PATCH, UNIT};
use crate::gguf::{self, BF16, F32, Gguf};
use crate::lanes::Shared;
use crate::nemo::embed::Pages;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// What a buffer's slice begins at a multiple of, whatever the card.
pub const ALIGN: usize = 256;

/// The longest side that a header may name, ten times the real one's. The table that turns has a row for every patch of it, so a header
/// that names 4 billion would ask for 20 GB and more when the encoder is opened.
const LONGEST: usize = 1 << 14;

/// The sizes and settings of an encoder.
#[derive(Clone, PartialEq, Debug)]
pub struct Sizes {
    pub width: usize,
    pub heads: usize,
    /// Hidden values of a feed-forward part.
    pub hidden: usize,
    /// Numbers of a token's row: the text model's width.
    pub out: usize,
    pub blocks: usize,
    /// Pixels of the longest side a picture may have.
    pub longest: usize,
    pub eps: f32,
    pub base: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Sizes {
    pub fn head(&self) -> usize {
        self.width / self.heads
    }

    /// Of the header `g`, or what in it this encoder does not take.
    fn of(g: &Gguf) -> Result<Sizes, String> {
        let word = |key: &str| g.strings.get(key).map(String::as_str);
        if word("clip.projector_type") != Some("pixtral") {
            return Err(format!("its projector is {}, and this encoder is for pixtral", word("clip.projector_type").unwrap_or("not named")));
        }
        let int = |key: &str| g.ints.get(&format!("clip.vision.{key}")).map(|&v| v as usize).ok_or_else(|| format!("it has no clip.vision.{key}"));
        let float = |key: &str| g.floats.get(key).copied().ok_or_else(|| format!("it has no {key}"));
        let three = |key: &str| -> Result<[f32; 3], String> { Ok([float(&format!("clip.vision.{key}[0]"))? as f32, float(&format!("clip.vision.{key}[1]"))? as f32, float(&format!("clip.vision.{key}[2]"))? as f32]) };
        let s = Sizes {
            width: int("embedding_length")?,
            heads: int("attention.head_count")?,
            hidden: int("feed_forward_length")?,
            out: int("projection_dim")?,
            blocks: int("block_count")?,
            longest: int("preproc_image_size")?,
            eps: float("clip.vision.attention.layer_norm_epsilon")? as f32,
            base: float("clip.rope.freq_base")?,
            mean: three("image_mean")?,
            std: three("image_std")?,
        };
        if (int("patch_size")?, int("spatial_merge_size")?) != (PATCH, MERGE) || word("clip.vision.image_resize_algo") != Some("bicubic_opencv") || g.ints.get("clip.use_silu") != Some(&1) {
            return Err(format!("this encoder takes patches of {PATCH} pixels, {MERGE} by {MERGE} of them a token, the resize bicubic_opencv and silu"));
        }
        let fits = s.width.is_power_of_two() && s.width >= 64 && s.heads > 0 && s.width % s.heads == 0 && s.head() % 8 == 0;
        if !fits || [s.hidden, s.out].iter().any(|&n| n == 0 || n % 64 != 0) || s.blocks == 0 || s.longest == 0 || s.longest > LONGEST || s.longest % UNIT != 0 {
            return Err(format!("its sizes are not ones the kernels take: a width of {} in {} heads, {} hidden values, rows of {}, {} blocks, pictures of up to {} pixels", s.width, s.heads, s.hidden, s.out, s.blocks, s.longest));
        }
        Ok(s)
    }
}

/// A tensor of a block, in the order of `Layout::block`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum In {
    Ln1,
    Q,
    K,
    V,
    Out,
    Ln2,
    Gate,
    Up,
    Down,
}

/// Bytes of the file and where they go in the memory that they are read into.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Span {
    pub at: u64,
    pub to: usize,
    pub bytes: usize,
}

/// Where the weights lie.
pub struct Layout {
    /// A block's tensors: where each begins within the block, the same in every block.
    pub block: [usize; 9],
    /// The first byte of each block, and the bytes of one.
    pub blocks: Vec<u64>,
    pub block_bytes: usize,
    /// The matrices behind the last block, one behind another in the memory: the merger's, the projection's first and second.
    pub last: [Span; 3],
    /// Small tensors read at the start: the patches' matrix, the norm behind it, the merger's norm, the row of a break.
    pub patch: Span,
    pub pre_norm: Span,
    pub merger_norm: Span,
    pub row_break: Span,
}

impl Layout {
    fn of(g: &Gguf, s: &Sizes) -> Result<Layout, String> {
        let find = |name: &str, typ: u32, dims: &[usize]| -> Result<Span, String> {
            let t = g.tensors.get(name).ok_or_else(|| format!("it has no tensor {name}"))?;
            if t.typ != typ || t.dims.iter().map(|&d| d as usize).ne(dims.iter().copied()) {
                return Err(format!("{name} is {} {:?}, where the encoder reads {} {dims:?}", gguf::type_name(t.typ), t.dims, gguf::type_name(typ)));
            }
            Ok(Span { at: t.offset, to: 0, bytes: t.bytes() })
        };
        let (w, h) = (s.width, s.hidden);
        let tensors: [(&str, u32, &[usize]); 9] = [
            ("ln1", F32, &[w]),
            ("attn_q", BF16, &[w, w]),
            ("attn_k", BF16, &[w, w]),
            ("attn_v", BF16, &[w, w]),
            ("attn_out", BF16, &[w, w]),
            ("ln2", F32, &[w]),
            ("ffn_gate", BF16, &[w, h]),
            ("ffn_up", BF16, &[w, h]),
            ("ffn_down", BF16, &[h, w]),
        ];
        let (mut block, mut blocks, mut block_bytes) = ([0; 9], vec![], 0);
        for b in 0..s.blocks {
            let spans = tensors.iter().map(|(name, typ, dims)| find(&format!("v.blk.{b}.{name}.weight"), *typ, dims)).collect::<Result<Vec<Span>, String>>()?;
            let first = spans.iter().map(|t| t.at).min().expect("nine tensors");
            let end = spans.iter().map(|t| t.at + t.bytes as u64).max().expect("nine tensors");
            let these: [usize; 9] = std::array::from_fn(|i| (spans[i].at - first) as usize);
            if b == 0 {
                (block, block_bytes) = (these, spans.iter().map(|t| t.bytes).sum());
            }
            if these != block || end - first != block_bytes as u64 || these.iter().any(|at| at % ALIGN != 0) {
                return Err(format!("the tensors of block {b} are not one stretch of the file, laid out as block 0's are"));
            }
            blocks.push(first);
        }
        let mut last = [find("mm.patch_merger.weight", F32, &[MERGE * MERGE * w, w])?, find("mm.1.weight", BF16, &[w, s.out])?, find("mm.2.weight", BF16, &[s.out, s.out])?];
        last[1].to = last[0].bytes.next_multiple_of(ALIGN);
        last[2].to = (last[1].to + last[1].bytes).next_multiple_of(ALIGN);
        let patch = find("v.patch_embd.weight", F32, &[PATCH, PATCH, 3, w])?;
        assert_eq!(patch.bytes, 4 * NUMBERS * w);
        Ok(Layout {
            block,
            blocks,
            block_bytes,
            last,
            patch,
            pre_norm: find("v.pre_ln.weight", F32, &[w])?,
            merger_norm: find("mm.input_norm.weight", F32, &[w])?,
            row_break: find("v.token_embd.img_break", F32, &[s.out])?,
        })
    }

    /// The most bytes of weights that are read at once.
    pub fn room(&self) -> usize {
        self.block_bytes.max(self.last[2].to + self.last[2].bytes)
    }
}

/// What the file's header says, or why this encoder does not take the file. None of its weights are read.
pub fn header(path: &Path) -> io::Result<(Sizes, Layout)> {
    let g = gguf::read(path)?;
    Sizes::of(&g)
        .and_then(|s| Layout::of(&g, &s).map(|l| (s, l)))
        .map_err(|what| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {what}", path.display())))
}

/// Reads at once, each on a handle of its own: Windows makes the reads of one handle wait for each other.
const READERS: usize = 8;
/// Bytes of a read.
const PIECE: usize = 2 << 20;

struct Reader {
    file: File,
    pages: Pages,
    failed: Option<io::Error>,
}

/// The file open for reading, past the system's cache: it would keep the weights in the RAM that the experts need.
pub struct Weights {
    name: String,
    readers: Vec<Mutex<Reader>>,
}

impl Weights {
    pub fn open(path: &Path) -> io::Result<Weights> {
        let reader = || -> io::Result<_> { Ok(Mutex::new(Reader { file: crate::store::open_unbuffered(path)?, pages: Pages::default(), failed: None })) };
        let readers = (0..READERS).map(|_| reader()).collect::<io::Result<_>>().map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Ok(Weights { name: path.display().to_string(), readers })
    }

    /// The bytes of `spans` into `memory`, which is only written. After an error it holds some of them.
    pub fn read(&self, spans: &[Span], memory: &mut [u8]) -> io::Result<()> {
        assert!(spans.iter().all(|s| s.to + s.bytes <= memory.len()));
        let pieces: Vec<Span> = spans.iter().flat_map(|s| (0..s.bytes).step_by(PIECE).map(|p| Span { at: s.at + p as u64, to: s.to + p, bytes: PIECE.min(s.bytes - p) })).collect();
        let (next, memory) = (AtomicUsize::new(0), Shared(memory.as_mut_ptr()));
        crate::cpu::run(READERS.min(pieces.len()), &|r| {
            let Reader { file, pages, failed } = &mut *self.readers[r].lock().unwrap();
            while let Some(p) = pieces.get(next.fetch_add(1, Relaxed)) {
                match pages.read(file, p.at, p.bytes) {
                    // Safety: inside `memory`, as asserted; each piece has places of its own, where the spans do not overlap.
                    Ok(bytes) => unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), memory.at(p.to), p.bytes) },
                    Err(e) => {
                        *failed = Some(e);
                        next.store(pieces.len(), Relaxed);
                    }
                }
            }
        });
        let failed: Vec<io::Error> = self.readers.iter().filter_map(|r| r.lock().unwrap().failed.take()).collect();
        match failed.into_iter().next() {
            Some(e) => Err(io::Error::new(e.kind(), format!("{}: {e}", self.name))),
            None => Ok(()),
        }
    }

    /// One span as floats.
    pub fn floats(&self, span: Span) -> io::Result<Vec<f32>> {
        let mut bytes = vec![0; span.bytes];
        self.read(&[Span { to: 0, ..span }], &mut bytes)?;
        Ok(gguf::f32s(&bytes))
    }
}
