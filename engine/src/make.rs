//! `make`: the model files the app lists as made on this PC, written from the files they are made of,
//! byte for byte as llama.cpp's llama-quantize (build b12977) wrote them, and for one of them as the
//! lab's gguf_retype.py and then llama-quantize did, in one pass. Neither llama.cpp nor Python is needed.
//!
//!   engine make RECIPE IN OUT [--threads N]
//!   engine make RECIPE IN --against REF [--tensors FROM..TO] [--threads N]
//!
//! The recipes (docs/qwen4-35b.md, sections 7, 9 and 10):
//!
//! - `head-q4`: IN is Qwen4-35B-A3B's drafting head, mtp-Qwen4-35B-A3B-Q8_0.gguf. Every Q8_0 tensor
//!   becomes Q4_0; the F32 and BF16 ones are copied. OUT is mtp-Qwen4-35B-A3B-Q4_0.gguf, as
//!   `llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q4_0 IN OUT
//!   Q4_0` made it.
//! - `experts-iq4nl`: IN is Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf, the first of the two files of the
//!   8-bit model. The experts (ffn_gate_exps, ffn_up_exps, ffn_down_exps) become IQ4_NL; every other
//!   tensor is copied. OUT is the first file of the model with its experts in IQ4_NL,
//!   Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf, as `llama-quantize --allow-requantize
//!   --keep-split --tensor-type ffn_gate_exps=iq4_nl --tensor-type ffn_up_exps=iq4_nl --tensor-type
//!   ffn_down_exps=iq4_nl IN PREFIX Q8_0` made it. Its second file is the same as IN's second file.
//! - `uncensored-iq4nl`: IN is Qwen4-35B-A3B-Uncensored-Q8_0.gguf. The BF16 tensors the stock file holds
//!   in Q8_0 (hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up, ssm_beta_alpha,
//!   output_hc_down, output_hc_up) become Q8_0 as lab/gguf_retype.py rounds, ple_conv1d becomes F16,
//!   and the experts become IQ4_NL. OUT is Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf, as
//!   gguf_retype.py and then llama-quantize (the same --tensor-type flags, Q8_0) made it, without the
//!   59 GB file between the two.
//!
//! The made file holds IN's key-value pairs in their order, but for general.quantization_version and
//! general.file_type, which llama-quantize removes and appends again, and the split keys, which it
//! removes and, for a model kept in two files, appends again for the first one (split.no, split.count,
//! split.tensors.count); then IN's tensors in IN's order, each one's data at the next multiple of 32
//! bytes, the gaps zeros, as gguf.cpp writes a file. Before anything is written, IN is checked to be
//! the recipe's source: its tensors' count, names, shapes and types.
//!
//! Progress goes to standard output, a line for each tensor as it is done ("[i/n] NAME ..."), and a
//! last line "made N tensors, B bytes"; errors go to standard error, with exit status 1. OUT is
//! written as OUT.part and takes OUT's name only once it is whole, so that a make that fails or is
//! stopped (killed, the PC off) leaves no file under OUT's name; an OUT whose name already ends in
//! .part is written in place, and removed if the make fails. --threads N (default: all of the
//! machine's) sets the threads that compute.
//!
//! With --against REF, nothing is written: the same bytes go through the same steps into a comparer
//! that reads REF at the same offsets, and the command says whether they are equal or where they first
//! differ (exit status 1). --tensors FROM..TO (the numbers of the progress lines, both included) limits
//! the tensors whose data are computed and compared; the header is compared always.

mod header;
mod quants;

use crate::gguf;
use header::{Header, Info};
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

/// The alignment of the tensors' data in the made files (GGUF's default; the sources set no other).
const ALIGN: u64 = 32;
/// The bytes of IN read at once, and the buffers in flight between reading, computing and writing.
const CHUNK: usize = 64 << 20;
const BUFFERS: usize = 4;

/// What becomes of a tensor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Job {
    /// Its bytes, as they are.
    Copy,
    /// Q8_0 into Q4_0, as llama-quantize does (quants::q4_0).
    Q4_0,
    /// Q8_0 into IQ4_NL, as llama-quantize does without an importance matrix (quants::iq4_nl).
    Iq4Nl,
    /// BF16 into Q8_0, as lab/gguf_retype.py does (quants::q8_0_numpy).
    Q8_0Numpy,
    /// BF16 into F16, as lab/gguf_retype.py does.
    F16,
}

impl Job {
    /// The type a tensor must have for this job (any, for a copy).
    fn takes(self) -> Option<u32> {
        match self {
            Job::Copy => None,
            Job::Q4_0 | Job::Iq4Nl => Some(gguf::Q8_0),
            Job::Q8_0Numpy | Job::F16 => Some(gguf::BF16),
        }
    }

    /// The type it gives a tensor of type `typ`.
    fn gives(self, typ: u32) -> u32 {
        match self {
            Job::Copy => typ,
            Job::Q4_0 => gguf::Q4_0,
            Job::Iq4Nl => gguf::IQ4_NL,
            Job::Q8_0Numpy => gguf::Q8_0,
            Job::F16 => gguf::F16,
        }
    }

    /// The bytes it takes and gives for one unit of work: a block of 32 weights, or one weight.
    fn units(self) -> (usize, usize) {
        match self {
            Job::Copy => (1, 1),
            Job::Q4_0 | Job::Iq4Nl => (34, 18),
            Job::Q8_0Numpy => (64, 34),
            Job::F16 => (2, 2),
        }
    }

    /// Whole units of input into output.
    fn run(self, input: &[u8], out: &mut [u8]) {
        match self {
            Job::Copy => out.copy_from_slice(input),
            Job::Q4_0 => input.chunks_exact(34).zip(out.chunks_exact_mut(18)).for_each(|(i, o)| quants::q4_0(&quants::q8_0_weights(i), o)),
            Job::Iq4Nl => quants::iq4_nl_from_q8_0(input, out),
            Job::Q8_0Numpy => input.chunks_exact(64).zip(out.chunks_exact_mut(34)).for_each(|(i, o)| quants::q8_0_numpy(&quants::bf16_weights(i), o)),
            Job::F16 => quants::f16_from_bf16(input, out),
        }
    }

    /// `run` on `threads` threads, each a run of whole units; returns the bytes given.
    fn convert(self, input: &[u8], out: &mut [u8], threads: usize) -> usize {
        let (inu, outu) = self.units();
        let units = input.len() / inu;
        let out = &mut out[..units * outu];
        if units < 4096 || threads < 2 {
            self.run(input, out);
        } else {
            let per = units.div_ceil(threads);
            thread::scope(|s| {
                for (i, o) in input.chunks(per * inu).zip(out.chunks_mut(per * outu)) {
                    s.spawn(move || self.run(i, o));
                }
            });
        }
        units * outu
    }
}

/// A file `make` writes.
pub struct Recipe {
    /// The word the command takes.
    pub name: &'static str,
    /// The file it is made from, and the file it makes (the first of two for experts-iq4nl).
    pub source: &'static str,
    pub made: &'static str,
    /// IN's tensors: how many, and a fingerprint of their names, shapes and types, in order.
    pub tensors: usize,
    pub fingerprint: u64,
    /// The made file's general.file_type (llama.cpp's llama_ftype: 2 is Q4_0, 7 is Q8_0).
    pub file_type: u32,
    /// Whether IN is the first of two files and the made file is too (llama-quantize --keep-split).
    pub keep_split: bool,
    /// What becomes of a tensor, by its name and type.
    pub job: fn(&str, u32) -> Job,
    /// How many of IN's tensors each job other than a copy takes.
    pub counts: &'static [(Job, usize)],
}

/// llama-quantize's --tensor-type patterns for the experts match any name that holds them.
fn expert(name: &str) -> bool {
    ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().any(|p| name.contains(p))
}

/// A name without its layer ("blk.N.") and without ".weight", as lab/gguf_retype.py's kinds are named.
fn kind(name: &str) -> &str {
    let rest = name.strip_prefix("blk.").and_then(|r| {
        let digits = r.bytes().take_while(u8::is_ascii_digit).count();
        (digits > 0 && r[digits..].starts_with('.')).then(|| &r[digits + 1..])
    });
    let rest = rest.unwrap_or(name);
    rest.strip_suffix(".weight").unwrap_or(rest)
}

pub const RECIPES: [Recipe; 3] = [
    Recipe {
        name: "head-q4",
        source: "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        made: "mtp-Qwen4-35B-A3B-Q4_0.gguf",
        tensors: 32,
        fingerprint: 0x01d9_7ef5_3349_cb16,
        file_type: 2,
        keep_split: false,
        job: |_, typ| if typ == gguf::Q8_0 { Job::Q4_0 } else { Job::Copy },
        counts: &[(Job::Q4_0, 19)],
    },
    Recipe {
        name: "experts-iq4nl",
        source: "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        made: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf",
        tensors: 911,
        fingerprint: 0x3958_d87e_11c1_63cd,
        file_type: 7,
        keep_split: true,
        job: |name, _| if expert(name) { Job::Iq4Nl } else { Job::Copy },
        counts: &[(Job::Iq4Nl, 123)],
    },
    Recipe {
        name: "uncensored-iq4nl",
        source: "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        made: "Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf",
        tensors: 882,
        fingerprint: 0x7245_827a_7bab_b5de,
        file_type: 7,
        keep_split: false,
        job: |name, _| match kind(name) {
            _ if expert(name) => Job::Iq4Nl,
            "hc_attn_down_inject" | "hc_attn_up" | "hc_ffn_down_inject" | "hc_ffn_up" | "ssm_beta_alpha" | "output_hc_down" | "output_hc_up" => Job::Q8_0Numpy,
            "ple_conv1d" => Job::F16,
            _ => Job::Copy,
        },
        counts: &[(Job::Iq4Nl, 120), (Job::Q8_0Numpy, 192), (Job::F16, 1)],
    },
];

/// A fingerprint (FNV-1a, 64 bits) of the tensors' names, shapes and types, in order.
pub fn fingerprint(infos: &[Info]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| bytes.iter().for_each(|&b| h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    for t in infos {
        eat(t.name.as_bytes());
        eat(&[0]);
        eat(&(t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| eat(&d.to_le_bytes()));
        eat(&t.typ.to_le_bytes());
    }
    h
}

fn type_name(typ: u32) -> String {
    match typ {
        gguf::F32 => "f32".into(),
        gguf::F16 => "f16".into(),
        gguf::Q4_0 => "q4_0".into(),
        gguf::Q8_0 => "q8_0".into(),
        gguf::IQ4_NL => "iq4_nl".into(),
        gguf::BF16 => "bf16".into(),
        t => format!("ggml type {t}"),
    }
}

/// The made file, worked out before any tensor's data: each tensor's job, its bytes in IN and in the
/// made file, the made file's tensor infos and header, and its size.
struct Plan {
    jobs: Vec<Job>,
    src_bytes: Vec<u64>,
    out: Vec<Info>,
    out_bytes: Vec<u64>,
    header: Vec<u8>,
    total: u64,
}

/// The keys llama-quantize removes from the source's; the first two it appends again at once.
const MOVED: [&str; 5] = ["general.quantization_version", "general.file_type", "split.no", "split.count", "split.tensors.count"];

fn plan(recipe: &Recipe, src: &Header) -> Result<Plan, String> {
    let wrong = |what: String| Err(format!("IN is not {}, which {} makes {} from: {what}", recipe.source, recipe.name, recipe.made));
    if src.version != header::VERSION {
        return wrong(format!("it is GGUF version {}, not {}", src.version, header::VERSION));
    }
    if src.infos.len() != recipe.tensors {
        return wrong(format!("it holds {} tensors, not {}", src.infos.len(), recipe.tensors));
    }
    if src.alignment != ALIGN {
        return wrong(format!("its data are aligned to {} bytes, not {ALIGN}", src.alignment));
    }
    let jobs: Vec<Job> = src.infos.iter().map(|t| (recipe.job)(&t.name, t.typ)).collect();
    let mut src_bytes = vec![];
    for (t, job) in src.infos.iter().zip(&jobs) {
        if job.takes().is_some_and(|typ| typ != t.typ) {
            return wrong(format!("its tensor {} is {}, not {}", t.name, type_name(t.typ), type_name(job.takes().unwrap())));
        }
        match header::data_bytes(t.typ, &t.dims) {
            Some(bytes) => src_bytes.push(bytes),
            None => return wrong(format!("its tensor {} is {} of shape {:?}, which make does not read", t.name, type_name(t.typ), t.dims)),
        }
    }
    for &(job, count) in recipe.counts {
        let n = jobs.iter().filter(|&&j| j == job).count();
        if n != count {
            return wrong(format!("{n} of its tensors are for {job:?}, not {count}"));
        }
    }
    let split = (src.int("split.count").unwrap_or(1), src.int("split.no").unwrap_or(0), src.int("split.tensors.count"));
    match (recipe.keep_split, split) {
        (true, (2, 0, Some(total))) if total > src.infos.len() as i64 => {}
        (true, _) => return wrong("it is not the first of two files".into()),
        (false, (1, _, _)) => {}
        (false, _) => return wrong("it is one of several files".into()),
    }
    let found = fingerprint(&src.infos);
    if found != recipe.fingerprint {
        return wrong(format!("its tensors' names, shapes or types differ (fingerprint {found:#018x}, not {:#018x})", recipe.fingerprint));
    }

    let mut kvs: Vec<Vec<u8>> = src.kvs.iter().filter(|kv| !MOVED.contains(&kv.key.as_str())).map(|kv| kv.raw.clone()).collect();
    kvs.push(header::kv_u32("general.quantization_version", 2)); // GGML_QNT_VERSION
    kvs.push(header::kv_u32("general.file_type", recipe.file_type));
    if recipe.keep_split {
        kvs.push(header::kv_u16("split.no", 0));
        kvs.push(header::kv_u16("split.count", split.0 as u16));
        kvs.push(header::kv_i32("split.tensors.count", split.2.unwrap() as i32));
    }
    let (mut out, mut out_bytes, mut at) = (vec![], vec![], 0u64);
    for (t, job) in src.infos.iter().zip(&jobs) {
        let typ = job.gives(t.typ);
        let bytes = header::data_bytes(typ, &t.dims).ok_or_else(|| format!("{} cannot be {}: its rows are not whole blocks", t.name, type_name(typ)))?;
        out.push(Info { name: t.name.clone(), dims: t.dims.clone(), typ, offset: at });
        out_bytes.push(bytes);
        at += bytes.div_ceil(ALIGN) * ALIGN;
    }
    let header = header::write(&kvs, &out, ALIGN);
    let total = header.len() as u64 + at;
    Ok(Plan { jobs, src_bytes, out, out_bytes, header, total })
}

/// Where the made bytes go: OUT, or a comparer that reads REF at the same offsets.
enum Sink {
    Write(BufWriter<File>),
    Against { file: File, at: u64, len: u64, buf: Vec<u8> },
}

impl Sink {
    /// Writes `bytes` at `at` (the next byte, when writing), or compares them with REF's there.
    /// Returns where they first differ, and how many of their units of `unit` bytes differ.
    fn put(&mut self, at: u64, bytes: &[u8], unit: usize) -> io::Result<Option<(u64, usize)>> {
        match self {
            Sink::Write(w) => w.write_all(bytes).map(|_| None),
            Sink::Against { file, at: pos, len, buf } => {
                if *pos != at {
                    file.seek(SeekFrom::Start(at))?;
                    *pos = at;
                }
                let have = (*len).saturating_sub(at).min(bytes.len() as u64) as usize;
                buf.resize(have, 0);
                file.read_exact(&mut buf[..have])?;
                *pos += have as u64;
                if have == bytes.len() && buf[..] == bytes[..] {
                    return Ok(None);
                }
                let first = (0..have).find(|&i| buf[i] != bytes[i]).unwrap_or(have);
                let differ = bytes.chunks(unit).zip(buf.chunks(unit)).filter(|(a, b)| a != b).count() + (bytes.len() - have).div_ceil(unit);
                Ok(Some((at + first as u64, differ)))
            }
        }
    }
}

/// One piece of a tensor's data between the stages: a buffer, the bytes of it used, and whether it is
/// the tensor's last piece. `made` says which pool the buffer returns to.
struct Piece {
    tensor: usize,
    buf: Vec<u8>,
    len: usize,
    last: bool,
    made: bool,
}

/// What a run came to.
#[derive(Debug, PartialEq)]
pub enum Outcome {
    Made { tensors: usize, bytes: u64 },
    Equal { from: usize, to: usize, bytes: u64 },
    Differs(String),
}

/// Makes `recipe`'s file from IN: into OUT, or with `against`, into the comparer with REF, for the
/// tensors `from..to` (0-based, `to` excluded) of the whole.
pub fn make(recipe: &Recipe, input: &Path, out: Option<&Path>, against: Option<&Path>, range: Option<(usize, usize)>, threads: usize) -> Result<Outcome, String> {
    let src = Header::read(input).map_err(|e| format!("cannot read IN's header ({}): {e}", input.display()))?;
    let plan = plan(recipe, &src)?;
    let n = plan.out.len();
    let (from, to) = range.unwrap_or((0, n));
    if from >= to || to > n {
        return Err(format!("--tensors: IN holds tensors 1..{n}"));
    }
    let mut sink = match (out, against) {
        (Some(path), None) => {
            if path.exists() && same_file(path, input) {
                return Err("OUT is IN".into());
            }
            // Written under a name of its own (`writing`), which a file left there by a make stopped
            // before loses first rather than its bytes, as a file at OUT then loses its name to the
            // whole one: were either a hard link to IN, truncating it would empty IN.
            let writing = writing(path);
            if writing.is_file() {
                std::fs::remove_file(&writing).map_err(|e| format!("cannot replace {}: {e}", writing.display()))?;
            }
            Sink::Write(BufWriter::with_capacity(1 << 20, File::create(&writing).map_err(|e| format!("cannot create {}: {e}", writing.display()))?))
        }
        (None, Some(path)) => {
            let file = File::open(path).map_err(|e| format!("cannot open REF ({}): {e}", path.display()))?;
            let len = file.metadata().map_err(|e| e.to_string())?.len();
            Sink::Against { file, at: 0, len, buf: vec![] }
        }
        _ => return Err("make takes OUT, or --against REF".into()),
    };
    let comparing = against.is_some();
    let mut run = || -> io::Result<Outcome> {
        if let Some((at, _)) = sink.put(0, &plan.header, 1)? {
            return Ok(Outcome::Differs(format!("differs in the header, at byte {at} of {}", plan.header.len())));
        }
        if let Some(diff) = pipeline(input, &src, &plan, from..to, threads, &mut sink, comparing)? {
            return Ok(Outcome::Differs(diff));
        }
        match &mut sink {
            Sink::Write(w) => {
                w.flush()?;
                w.get_ref().sync_all()?;
                Ok(Outcome::Made { tensors: n, bytes: plan.total })
            }
            Sink::Against { len, .. } if to == n && *len != plan.total => Ok(Outcome::Differs(format!("REF is {len} bytes, the made file {}", plan.total))),
            Sink::Against { .. } => {
                let bytes = plan.header.len() as u64 + (from..to).map(|i| plan.out_bytes[i].div_ceil(ALIGN) * ALIGN).sum::<u64>();
                Ok(Outcome::Equal { from, to, bytes })
            }
        }
    };
    let outcome = run();
    if let Some(path) = out {
        drop(sink);
        let writing = writing(path);
        let named = match outcome {
            Ok(Outcome::Made { .. }) if writing != path => std::fs::rename(&writing, path).map_err(|e| format!("cannot name the made file OUT ({}): {e}", path.display())),
            Ok(Outcome::Made { .. }) => Ok(()),
            _ => Err(String::new()),
        };
        if let Err(why) = named {
            let _ = std::fs::remove_file(&writing);
            if !why.is_empty() {
                return Err(why);
            }
        }
    }
    outcome.map_err(|e| e.to_string())
}

/// Where `make` writes OUT until it is whole: OUT.part, or OUT itself where its name already ends
/// in .part (the app's, app/models/make.mjs, which gives the file its name once it has checked it).
fn writing(out: &Path) -> PathBuf {
    if out.extension().is_some_and(|e| e.eq_ignore_ascii_case("part")) {
        return out.to_path_buf();
    }
    let mut name = out.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

fn same_file(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Reads the tensors `range` of IN, computes them, and puts them in the sink: three threads in a row
/// (reading, computing on `threads` more, putting), so that the drive and the CPU work at once.
/// Returns where the made bytes first differ from REF's, if they do.
fn pipeline(input: &Path, src: &Header, plan: &Plan, range: std::ops::Range<usize>, threads: usize, sink: &mut Sink, comparing: bool) -> io::Result<Option<String>> {
    let (to_worker, from_reader) = mpsc::channel::<Piece>();
    let (to_sink, from_worker) = mpsc::channel::<Piece>();
    let (free_in, free_in_rx) = mpsc::channel::<Vec<u8>>();
    let (free_out, free_out_rx) = mpsc::channel::<Vec<u8>>();
    for _ in 0..BUFFERS {
        free_in.send(vec![0; CHUNK]).unwrap();
        free_out.send(vec![0; CHUNK]).unwrap();
    }
    let reader_range = range.clone();
    thread::scope(|s| {
        let reader = s.spawn(move || -> io::Result<()> {
            let mut f = File::open(input)?;
            for i in reader_range {
                let unit = plan.jobs[i].units().0;
                f.seek(SeekFrom::Start(src.data + src.infos[i].offset))?;
                let mut left = plan.src_bytes[i] as usize;
                loop {
                    let n = left.min(CHUNK / unit * unit);
                    let Ok(mut buf) = free_in_rx.recv() else { return Ok(()) };
                    f.read_exact(&mut buf[..n]).map_err(|e| match e.kind() {
                        io::ErrorKind::UnexpectedEof => io::Error::new(e.kind(), format!("IN is cut short: it ends inside its tensor {}", src.infos[i].name)),
                        _ => e,
                    })?;
                    left -= n;
                    if to_worker.send(Piece { tensor: i, buf, len: n, last: left == 0, made: false }).is_err() {
                        return Ok(()); // the later stages stopped
                    }
                    if left == 0 {
                        break;
                    }
                }
            }
            Ok(())
        });
        let back = free_in.clone();
        let worker = s.spawn(move || {
            for p in from_reader {
                let job = plan.jobs[p.tensor];
                let piece = if job == Job::Copy {
                    p
                } else {
                    let Ok(mut buf) = free_out_rx.recv() else { break };
                    let len = job.convert(&p.buf[..p.len], &mut buf, threads);
                    let _ = back.send(p.buf);
                    Piece { tensor: p.tensor, buf, len, last: p.last, made: true }
                };
                if to_sink.send(piece).is_err() {
                    break;
                }
            }
        });
        let put = put_all(plan, range.clone(), sink, from_worker, free_in, free_out, comparing);
        let computed = worker.join();
        let read = reader.join().unwrap_or_else(|_| Err(io::Error::other("the thread that reads IN failed")));
        let done = put?;
        computed.map_err(|_| io::Error::other("a thread that computes failed"))?;
        read?;
        match done {
            Ok(count) if count == range.len() => Ok(None),
            Ok(count) => Err(io::Error::other(format!("only {count} of {} tensors were made", range.len()))),
            Err(diff) => Ok(Some(diff)),
        }
    })
}

/// The sink's side of `pipeline`: puts each piece where it belongs in the made file, then the zeros
/// after a tensor, and prints a line for each tensor done. Returns the tensors done, or where the made
/// bytes first differ from REF's.
fn put_all(plan: &Plan, range: std::ops::Range<usize>, sink: &mut Sink, pieces: Receiver<Piece>, free_in: Sender<Vec<u8>>, free_out: Sender<Vec<u8>>, comparing: bool) -> io::Result<Result<usize, String>> {
    let n = plan.out.len();
    let start = plan.header.len() as u64;
    let mut at = start + plan.out[range.start].offset;
    let mut done = 0;
    let mut in_tensor = 0u64;
    for p in pieces {
        let (i, t) = (p.tensor, &plan.out[p.tensor]);
        let unit = match t.typ {
            gguf::Q4_0 | gguf::IQ4_NL => 18,
            gguf::Q8_0 => 34,
            gguf::F32 => 4,
            _ => 2,
        };
        if let Some((pos, differ)) = sink.put(at, &p.buf[..p.len], unit)? {
            let what = if unit >= 18 { "block" } else { "weight" };
            let index = (pos - start - t.offset) / unit as u64;
            let piece = p.len.div_ceil(unit);
            return Ok(Err(format!("differs in tensor [{}/{n}] {}, {what} {index} (byte {pos} of the file); {differ} of the {piece} {what}s of this piece of it differ", i + 1, t.name)));
        }
        at += p.len as u64;
        in_tensor += p.len as u64;
        let _ = if p.made { free_out.send(p.buf) } else { free_in.send(p.buf) };
        if p.last {
            debug_assert_eq!(in_tensor, plan.out_bytes[i]);
            let pad = (plan.out_bytes[i].div_ceil(ALIGN) * ALIGN - plan.out_bytes[i]) as usize;
            if let Some((pos, _)) = sink.put(at, &[0; ALIGN as usize][..pad], 1)? {
                return Ok(Err(format!("differs in the zeros after tensor [{}/{n}] {}, at byte {pos} of the file", i + 1, t.name)));
            }
            at += pad as u64;
            in_tensor = 0;
            let job = plan.jobs[i];
            let what = match job {
                Job::Copy => format!("{}, copied", type_name(t.typ)),
                _ => format!("{} -> {}", type_name(job.takes().unwrap()), type_name(t.typ)),
            };
            println!("[{}/{n}] {} {what}{}", i + 1, t.name, if comparing { ", equal" } else { "" });
            done += 1;
        }
    }
    Ok(Ok(done))
}

const USAGE: &str = "usage: engine make RECIPE IN OUT [--threads N]
       engine make RECIPE IN --against REF [--tensors FROM..TO] [--threads N]
       RECIPE: head-q4 | experts-iq4nl | uncensored-iq4nl (engine/src/make.rs)";

fn fail(what: String) -> ! {
    eprintln!("make: {what}");
    std::process::exit(1)
}

/// The command: `engine make ...` (see the module's documentation).
pub fn command(args: &[String]) -> io::Result<()> {
    let (mut words, mut threads, mut against, mut range) = (vec![], None, None, None);
    let mut i = 1;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().unwrap_or_else(|| fail(format!("{} needs a value\n{USAGE}", args[i])));
        match args[i].as_str() {
            "--threads" => threads = Some(value().parse::<usize>().ok().filter(|&n| n > 0).unwrap_or_else(|| fail("--threads needs a number above 0".into()))),
            "--against" => against = Some(PathBuf::from(value())),
            "--tensors" => {
                let v = value();
                let parsed = v.split_once("..").and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)));
                match parsed {
                    Some((a, b)) if a >= 1 && a <= b => range = Some((a - 1, b)),
                    _ => fail(format!("--tensors takes FROM..TO, the numbers of the progress lines (1 or more, FROM at most TO), not {v}")),
                }
            }
            flag if flag.starts_with("--") => fail(format!("unknown flag {flag}\n{USAGE}")),
            word => {
                words.push(word.to_string());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let wanted = if against.is_some() { 2 } else { 3 };
    if words.len() != wanted {
        fail(format!("{}\n{USAGE}", if against.is_some() { "with --against, make writes nothing: give RECIPE and IN only" } else { "make takes RECIPE, IN and OUT" }));
    }
    if range.is_some() && against.is_none() {
        fail("--tensors goes with --against only: a written file holds every tensor".into());
    }
    let recipe = RECIPES.iter().find(|r| r.name == words[0]).unwrap_or_else(|| fail(format!("no recipe {}\n{USAGE}", words[0])));
    let threads = threads.unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()));
    let out = words.get(2).map(PathBuf::from);
    match make(recipe, Path::new(&words[1]), out.as_deref(), against.as_deref(), range, threads) {
        Ok(Outcome::Made { tensors, bytes }) => println!("made {tensors} tensors, {bytes} bytes"),
        Ok(Outcome::Equal { from, to, bytes }) => println!("equal: the header and tensors {}..{to} of {}, {bytes} bytes compared", from + 1, recipe.tensors),
        Ok(Outcome::Differs(what)) => {
            println!("{what}");
            std::process::exit(1);
        }
        Err(what) => fail(what),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch folder of the test's own.
    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("keyhole-make-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Seeded test bytes.
    fn noise(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    /// Q8_0 blocks with sane scales (f16 between 2^-10 and 2^-3) and random codes.
    fn q8_0_blocks(blocks: usize, seed: u64) -> Vec<u8> {
        let mut raw = noise(blocks * 34, seed);
        for (b, block) in raw.chunks_exact_mut(34).enumerate() {
            let d = 0x1400u16 + ((b as u16).wrapping_mul(37) % 0x1000);
            block[..2].copy_from_slice(&d.to_le_bytes());
        }
        raw
    }

    /// BF16 weights of moderate size.
    fn bf16s(n: usize, seed: u64) -> Vec<u8> {
        noise(n, seed).chunks_exact(1).flat_map(|b| (0x3c00u16 + b[0] as u16 * 3 + ((b[0] as u16 & 1) << 15)).to_le_bytes()).collect()
    }

    /// A source GGUF of these settings and tensors, data aligned to 32, as llama.cpp writes one.
    fn source(path: &Path, kvs: &[Vec<u8>], tensors: &[(&str, Vec<u64>, u32, Vec<u8>)]) {
        let mut infos = vec![];
        let mut at = 0u64;
        for (name, dims, typ, data) in tensors {
            assert_eq!(header::data_bytes(*typ, dims), Some(data.len() as u64));
            infos.push(Info { name: name.to_string(), dims: dims.clone(), typ: *typ, offset: at });
            at += (data.len() as u64).div_ceil(32) * 32;
        }
        let mut bytes = header::write(kvs, &infos, 32);
        for (_, _, _, data) in tensors {
            bytes.extend_from_slice(data);
            bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        }
        std::fs::write(path, bytes).unwrap();
    }

    fn tensors() -> Vec<(&'static str, Vec<u64>, u32, Vec<u8>)> {
        vec![
            ("token_embd.weight", vec![64, 3], gguf::Q8_0, q8_0_blocks(6, 1)),
            ("blk.0.attn_norm.weight", vec![5], gguf::F32, noise(20, 2)),
            ("blk.0.ffn_gate_exps.weight", vec![64, 2, 3], gguf::Q8_0, q8_0_blocks(12, 3)),
            ("blk.0.hc_attn_up.weight", vec![32, 3], gguf::BF16, bf16s(96, 4)),
            ("blk.1.ple_conv1d.weight", vec![4, 7], gguf::BF16, bf16s(28, 5)),
            ("blk.1.indexer.k_proj.weight", vec![32, 2], gguf::BF16, bf16s(64, 6)),
            ("output.weight", vec![32, 5000], gguf::Q8_0, q8_0_blocks(5000, 7)),
        ]
    }

    fn recipe(fingerprint: u64, keep_split: bool) -> Recipe {
        Recipe {
            name: "test",
            source: "test.gguf",
            made: "made.gguf",
            tensors: 7,
            fingerprint,
            file_type: 7,
            keep_split,
            job: |name, typ| match kind(name) {
                _ if expert(name) => Job::Iq4Nl,
                "hc_attn_up" => Job::Q8_0Numpy,
                "ple_conv1d" => Job::F16,
                _ if typ == gguf::Q8_0 => Job::Q4_0,
                _ => Job::Copy,
            },
            counts: &[(Job::Iq4Nl, 1), (Job::Q8_0Numpy, 1), (Job::F16, 1), (Job::Q4_0, 2)],
        }
    }

    fn keys(path: &Path) -> Vec<String> {
        Header::read(path).unwrap().kvs.iter().map(|kv| kv.key.clone()).collect()
    }

    #[test]
    fn make_writes_what_gguf_reads_back() {
        let d = dir("write");
        let (src, out) = (d.join("src.gguf"), d.join("out.gguf"));
        let kvs = [
            header::kv_string("general.architecture", "qwen4exp"),
            header::kv_u32("general.quantization_version", 2),
            header::kv_u32("general.file_type", 7),
            header::kv_string("general.quantized_by", "someone"),
        ];
        let ts = tensors();
        source(&src, &kvs, &ts);
        let fp = fingerprint(&Header::read(&src).unwrap().infos);
        // A wrong fingerprint stops it before anything is written.
        let err = make(&recipe(fp ^ 1, false), &src, Some(&out), None, None, 3).unwrap_err();
        assert!(err.contains("fingerprint") && !out.exists(), "{err}");
        let outcome = make(&recipe(fp, false), &src, Some(&out), None, None, 3).unwrap();
        let size = std::fs::metadata(&out).unwrap().len();
        assert_eq!(outcome, Outcome::Made { tensors: 7, bytes: size });
        // The keys in IN's order, the two llama-quantize sets again at the end.
        assert_eq!(keys(&out), ["general.architecture", "general.quantized_by", "general.quantization_version", "general.file_type"]);
        let g = gguf::read(&out).unwrap();
        assert_eq!((g.ints["general.file_type"], g.ints["general.quantization_version"]), (7, 2));
        let mut file = File::open(&out).unwrap();
        let mut last_end = 0;
        for (name, dims, typ, data) in &ts {
            let t = &g.tensors[*name];
            assert_eq!(&t.dims, dims);
            assert_eq!(t.offset % 32, 0);
            assert!(t.offset >= last_end);
            last_end = t.offset + t.bytes() as u64;
            let job = recipe(fp, false).job;
            let want: Vec<u8> = match job(name, *typ) {
                Job::Copy => data.clone(),
                Job::Q4_0 => data.chunks_exact(34).flat_map(|b| {
                    let mut o = [0; 18];
                    quants::q4_0(&quants::q8_0_weights(b), &mut o);
                    o
                }).collect(),
                Job::Iq4Nl => data.chunks_exact(34).flat_map(|b| {
                    let mut o = [0; 18];
                    quants::iq4_nl(&quants::q8_0_weights(b), &mut o);
                    o
                }).collect(),
                Job::Q8_0Numpy => data.chunks_exact(64).flat_map(|b| {
                    let mut o = [0; 34];
                    quants::q8_0_numpy(&quants::bf16_weights(b), &mut o);
                    o
                }).collect(),
                Job::F16 => {
                    let mut o = vec![0; data.len()];
                    quants::f16_from_bf16(data, &mut o);
                    o
                }
            };
            let wanted_type = job(name, *typ).gives(*typ);
            assert_eq!(g.bytes(&mut file, name, wanted_type).unwrap(), want, "{name}");
        }
        assert_eq!(size, last_end.div_ceil(32) * 32);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn against_finds_the_first_difference() {
        let d = dir("against");
        let (src, out) = (d.join("src.gguf"), d.join("out.gguf"));
        source(&src, &[header::kv_u32("general.file_type", 7)], &tensors());
        let fp = fingerprint(&Header::read(&src).unwrap().infos);
        let r = recipe(fp, false);
        make(&r, &src, Some(&out), None, None, 2).unwrap();
        let size = std::fs::metadata(&out).unwrap().len();
        let equal = make(&r, &src, None, Some(&out), None, 2).unwrap();
        assert!(matches!(equal, Outcome::Equal { from: 0, to: 7, bytes } if bytes == size), "{equal:?}");
        // One byte of the experts' second block changed: found there, and not in a range without it.
        let g = gguf::read(&out).unwrap();
        let at = g.tensors["blk.0.ffn_gate_exps.weight"].offset as usize + 18 + 5;
        let mut bytes = std::fs::read(&out).unwrap();
        bytes[at] ^= 0x10;
        std::fs::write(&out, &bytes).unwrap();
        match make(&r, &src, None, Some(&out), None, 2).unwrap() {
            Outcome::Differs(what) => assert!(what.contains("[3/7] blk.0.ffn_gate_exps.weight, block 1 ") && what.contains("1 of the 12 blocks"), "{what}"),
            other => panic!("{other:?}"),
        }
        assert!(matches!(make(&r, &src, None, Some(&out), Some((3, 7)), 2).unwrap(), Outcome::Equal { from: 3, to: 7, .. }));
        // The header too, and a REF cut short.
        bytes[at] ^= 0x10;
        bytes[9] ^= 1;
        std::fs::write(&out, &bytes).unwrap();
        assert!(matches!(make(&r, &src, None, Some(&out), Some((6, 7)), 2).unwrap(), Outcome::Differs(w) if w.contains("header, at byte 9")));
        bytes[9] ^= 1;
        std::fs::write(&out, &bytes[..bytes.len() - 40]).unwrap();
        assert!(matches!(make(&r, &src, None, Some(&out), Some((6, 7)), 2).unwrap(), Outcome::Differs(w) if w.contains("output.weight")));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_kept_split_gets_the_split_keys_in_llama_quantizes_order() {
        let d = dir("split");
        let (src, out) = (d.join("src.gguf"), d.join("out.gguf"));
        let kvs = [
            header::kv_string("general.architecture", "qwen4exp"),
            header::kv_u32("general.file_type", 7),
            header::kv_u16("split.no", 0),
            header::kv_i32("split.tensors.count", 8),
            header::kv_u16("split.count", 2),
            header::kv_string("tokenizer.ggml.pre", "qwen2"),
        ];
        source(&src, &kvs, &tensors());
        let fp = fingerprint(&Header::read(&src).unwrap().infos);
        // A split source for a recipe of one file is refused.
        assert!(make(&recipe(fp, false), &src, Some(&out), None, None, 2).unwrap_err().contains("one of several files"));
        make(&recipe(fp, true), &src, Some(&out), None, None, 2).unwrap();
        assert_eq!(keys(&out), ["general.architecture", "tokenizer.ggml.pre", "general.quantization_version", "general.file_type", "split.no", "split.count", "split.tensors.count"]);
        let h = Header::read(&out).unwrap();
        let raw = |key: &str| h.kvs.iter().find(|kv| kv.key == key).unwrap().raw.clone();
        assert_eq!((raw("split.no"), raw("split.count"), raw("split.tensors.count")), (header::kv_u16("split.no", 0), header::kv_u16("split.count", 2), header::kv_i32("split.tensors.count", 8)));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_failure_part_way_leaves_no_out() {
        let d = dir("cut");
        let (src, out) = (d.join("src.gguf"), d.join("out.gguf"));
        source(&src, &[], &tensors());
        let fp = fingerprint(&Header::read(&src).unwrap().infos);
        let bytes = std::fs::read(&src).unwrap();
        std::fs::write(&src, &bytes[..bytes.len() - 1000]).unwrap();
        let err = make(&recipe(fp, false), &src, Some(&out), None, None, 2).unwrap_err();
        assert_eq!(err, "IN is cut short: it ends inside its tensor output.weight");
        assert!(!out.exists() && !writing(&out).exists());
        assert_eq!(make(&recipe(fp, false), &src, Some(&src), None, None, 2).unwrap_err(), "OUT is IN");
        // OUT a hard link to IN: IN keeps its bytes.
        std::fs::hard_link(&src, &out).unwrap();
        assert!(make(&recipe(fp, false), &src, Some(&out), None, None, 2).is_err());
        assert_eq!(std::fs::read(&src).unwrap(), bytes[..bytes.len() - 1000]);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// OUT holds the made file only once it is whole: until then it is OUT.part, which takes OUT's
    /// name at the end, so that a make stopped half way leaves nothing under OUT's name. Seen from
    /// another thread while a make runs: every look that finds OUT finds it whole.
    #[test]
    fn out_is_there_only_whole() {
        let d = dir("whole");
        let (src, out) = (d.join("src.gguf"), d.join("out.gguf"));
        source(&src, &[], &tensors());
        let fp = fingerprint(&Header::read(&src).unwrap().infos);
        let (made, looks) = std::thread::scope(|s| {
            let making = s.spawn(|| make(&recipe(fp, false), &src, Some(&out), None, None, 1));
            let mut looks = vec![];
            while !making.is_finished() {
                looks.push(std::fs::metadata(&out).ok().map(|m| m.len()));
            }
            (making.join().unwrap(), looks)
        });
        let Ok(Outcome::Made { bytes, .. }) = made else { panic!("{made:?}") };
        assert!(looks.iter().all(|&len| len.is_none_or(|len| len == bytes)), "OUT was there before it was whole: {} looks, the first of it {:?}", looks.len(), looks.iter().flatten().next());
        assert!(std::fs::metadata(&out).unwrap().len() == bytes && !writing(&out).exists());
        // An OUT named .part is written in place.
        let part = d.join("made.gguf.part");
        assert!(matches!(make(&recipe(fp, false), &src, Some(&part), None, None, 1), Ok(Outcome::Made { .. })) && part.exists() && !d.join("made.gguf.part.part").exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn kinds_are_named_as_gguf_retype_names_them() {
        assert_eq!(kind("blk.12.hc_attn_up.weight"), "hc_attn_up");
        assert_eq!(kind("output_hc_down.weight"), "output_hc_down");
        assert_eq!(kind("blk.x.ple_conv1d.weight"), "blk.x.ple_conv1d");
        assert_eq!(kind("blk.3.ssm_a"), "ssm_a");
        assert!(expert("blk.40.ffn_down_exps.weight") && !expert("blk.0.ffn_down_shexp.weight"));
    }
}
