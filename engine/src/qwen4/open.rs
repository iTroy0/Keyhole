//! The load (`Qwen4::open`): the fixed weights into VRAM, the buffers and their layout, the
//! kernels, the experts in their tiers, the head.

use super::*;

/// A fixed weight's products by packing, for a part of a projection or a whole matrix: Q8_0's, BF16's and each of the
/// K-quants a file has there (`open`'s `fixed` picks a layer's).
struct ByPacking {
    q8: Option<Two<Product>>,
    bf16: Option<Two<Product>>,
    k: Vec<(crate::kquants::Kq, Two<super::quants::KProduct>)>,
}

/// The tokens the head drafts over with KEYHOLE_HEAD_LIST=K (`k`): the first K of the vocabulary by number and every
/// control and user-defined token (the chat format's, the tool calls', the thinking tags); none for 0, which is all of
/// the vocabulary, as the launchers take it. A token outside the list is never drafted; the model checks every draft,
/// so the text is the same. The head's output matrix then holds the list's rows alone (`Head::list`). At 65,536 the
/// code reply gains 3 to 7%, prose and the code reply with the Swift adapter do not (results/archive/drafting-history.md, "The head's
/// drafts over a list of tokens").
pub(super) fn head_list(k: &str, vocab: usize, token_types: &[u32]) -> io::Result<Option<Vec<u32>>> {
    let k: usize = k.parse().map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, format!("KEYHOLE_HEAD_LIST is {k:?}: it takes a number of tokens, such as 65536, or 0 for all")))?;
    Ok((k > 0).then(|| (0..vocab as u32).filter(|&t| (t as usize) < k || matches!(token_types.get(t as usize), Some(3 | 4))).collect()))
}

/// Tensors of one type, one after another, as one buffer the kernels read: Q8_0, IQ4_NL and Q4_0
/// split (kernels::split: the scales behind the codes), F16 widened to f32, f32 and BF16 as stored,
/// K-quants and IQ4_XS as kquant_kernels::pack lays them out (quants.rs).
pub(super) fn load(g: &Gguf, file: &mut File, gpu: &Gpu, names: &[String], typ: u32) -> io::Result<Buffer> {
    load_lying(g, file, gpu, names, typ, None)
}

/// Streams a single large tensor directly from `file` into a VRAM buffer in chunks of ~16 MiB so
/// neither the full raw tensor nor the full packed copy sits in RAM at once.
fn load_stream(g: &Gguf, file: &mut File, gpu: &Gpu, name: &str, typ: u32) -> io::Result<Option<Buffer>> {
    const CHUNK: usize = 16 << 20;
    if g.lora.is_some() || g.converted.contains_key(name) || g.promoted.contains_key(name) {
        return Ok(None);
    }
    let t = g.stored(name, typ)?;
    let total_bytes = t.bytes();
    if total_bytes <= 32 << 20 {
        return Ok(None);
    }
    let kq = crate::kquants::Kq::of(typ);
    let plain_split = match typ {
        gguf::Q8_0 => Some((2usize, 32usize)),
        gguf::IQ4_NL | gguf::Q4_0 => Some((2, 16)),
        _ => None,
    };
    if plain_split.is_none() && kq.is_none() && !matches!(typ, gguf::F32 | gguf::BF16) {
        return Ok(None);
    }
    let named = |e: io::Error| io::Error::new(e.kind(), format!("{}: tensor {name}: {e}", t.file.display()));
    let mut own = match g.taken.contains(name) {
        true => Some(File::open(&t.file).map_err(named)?),
        false => None,
    };
    let reader = own.as_mut().unwrap_or(file);
    reader.seek(SeekFrom::Start(t.offset)).map_err(named)?;
    if let Some((head, body)) = plain_split {
        let block = head + body;
        let total = total_bytes / block;
        if total % 2 != 0 {
            return Ok(None);
        }
        // Multiple of 8 blocks keeps every chunk's head/body offset and size 16-byte aligned for write_buffer.
        let per = (CHUNK / block / 8 * 8).max(8);
        let buffer = gpu.storage(total_bytes as u64);
        let mut raw = vec![0u8; per * block];
        let mut bodies = vec![0u8; per * body];
        let mut heads = vec![0u8; per * head];
        let mut done = 0;
        while done < total {
            let n = per.min(total - done);
            reader.read_exact(&mut raw[..n * block]).map_err(named)?;
            kernels::split_into(&raw[..n * block], &mut bodies[..n * body], &mut heads[..n * head], head, body);
            gpu.load(&buffer, (done * body) as u64, &bodies[..n * body]);
            gpu.load(&buffer, (total * body + done * head) as u64, &heads[..n * head]);
            done += n;
        }
        return Ok(Some(buffer));
    }
    if let Some(kq) = kq {
        let block = kq.block_bytes();
        let total = total_bytes / block;
        // Multiple of 8 blocks keeps every body/tail chunk offset and size 16-byte aligned for write_buffer.
        let per = (CHUNK / block / 8 * 8).max(8);
        let buffer = gpu.storage(crate::kquant_kernels::vram_bytes(kq, total, 256) as u64);
        let mut raw = vec![0u8; per * block];
        let mut done = 0;
        while done < total {
            let n = per.min(total - done);
            reader.read_exact(&mut raw[..n * block]).map_err(named)?;
            crate::kquant_kernels::pack_stream(kq, &raw[..n * block], done, total, |off, bytes| {
                gpu.load(&buffer, off, bytes);
            });
            done += n;
        }
        return Ok(Some(buffer));
    }
    let buffer = gpu.storage(total_bytes as u64);
    let mut raw = vec![0u8; CHUNK];
    let mut done = 0;
    while done < total_bytes {
        let n = CHUNK.min(total_bytes - done);
        reader.read_exact(&mut raw[..n]).map_err(named)?;
        gpu.load(&buffer, done as u64, &raw[..n]);
        done += n;
    }
    Ok(Some(buffer))
}

/// `load`, with `turn` (its rows and columns) a K-quant's matrix turned (kquant_kernels::turn).
fn load_lying(g: &Gguf, file: &mut File, gpu: &Gpu, names: &[String], typ: u32, turn: Option<(usize, usize)>) -> io::Result<Buffer> {
    // F16 is asked for where a kernel reads f32 (the n-gram layer's convolution). A file that holds such a tensor in
    // BF16 (OpenUncensored's 8-bit file) gives the kernel the same f32: each weight is exactly its BF16 value.
    let wide = typ == gguf::F16 && names.iter().all(|name| g.tensors.get(name).is_some_and(|t| t.typ == gguf::BF16));
    if names.len() == 1 && turn.is_none() && !wide {
        if let Some(buffer) = load_stream(g, file, gpu, &names[0], typ)? {
            return Ok(buffer);
        }
    }
    let mut raw = vec![];
    for name in names {
        raw.extend(g.bytes(file, name, if wide { gguf::BF16 } else { typ })?);
    }
    let raw = match typ {
        gguf::Q8_0 | gguf::IQ4_NL | gguf::Q4_0 => {
            let mut packed = vec![0; raw.len()];
            kernels::split(&raw, &mut packed, 2, if typ == gguf::Q8_0 { 32 } else { 16 });
            packed
        }
        gguf::F16 if wide => raw.chunks_exact(2).flat_map(|h| [0, 0, h[0], h[1]]).collect(), // a bf16 is the high half of its f32
        gguf::F16 => raw.chunks_exact(2).flat_map(|h| half(u16::from_le_bytes([h[0], h[1]])).to_le_bytes()).collect(),
        t => match crate::kquants::Kq::of(t) {
            Some(kq) => {
                let mut packed = vec![0; crate::kquant_kernels::vram_bytes(kq, raw.len() / kq.block_bytes(), 256)];
                crate::kquant_kernels::pack(kq, &raw, &mut packed);
                match turn {
                    Some((rows, cols)) => crate::kquant_kernels::turn(kq, rows, cols, &packed),
                    None => packed,
                }
            }
            None => raw,
        },
    };
    Ok(gpu.weights(&raw))
}

/// A tensor's copy in IQ4_NL, `dir`/`name`.bin (KEYHOLE_IQ4), if the directory has one: `blocks`
/// blocks of 18 bytes as a model file holds them, laid out as `load` lays out the file's own
/// IQ4_NL. A directory may hold some layers' copies only: the others stay as the file has them.
fn load_copy(gpu: &Gpu, dir: &Path, name: &str, blocks: usize) -> io::Result<Option<Buffer>> {
    let path = dir.join(format!("{name}.bin"));
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read(&path).map_err(|e| io::Error::other(format!("KEYHOLE_IQ4: {}: {e}", path.display())))?;
    if raw.len() != blocks * 18 {
        return Err(io::Error::other(format!("KEYHOLE_IQ4: {} has {} bytes, and this tensor in IQ4_NL has {}", path.display(), raw.len(), blocks * 18)));
    }
    let mut packed = vec![0; raw.len()];
    kernels::split(&raw, &mut packed, 2, 16);
    Ok(Some(gpu.weights(&packed)))
}

/// f32 tensors one after another as bf16 (k::bf16s reads them), if every weight is a bf16 value
/// (its low half zero): the same numbers from half the bytes. Otherwise as stored, and false.
pub(super) fn load_halved(g: &Gguf, file: &mut File, gpu: &Gpu, names: &[String]) -> io::Result<(Buffer, bool)> {
    let mut raw = vec![];
    for name in names {
        raw.extend(g.bytes(file, name, gguf::F32)?);
    }
    let halved = raw.chunks_exact(4).all(|w| w[0] == 0 && w[1] == 0);
    Ok(match halved {
        true => (gpu.weights(&raw.chunks_exact(4).flat_map(|w| [w[2], w[3]]).collect::<Vec<u8>>()), true),
        false => (gpu.weights(&raw), false),
    })
}

/// The VRAM the driver would take at a session's first requests, taken at the load, so that the
/// budget the experts are sized against already holds it and the spare (`spare`) stays free once
/// a session has begun (results/placement.md, "The VRAM a session takes after the load"):
/// - The room for the kernels' registers put aside (their scratch), which the driver makes once, the
///   size the kernel that asks for the most needs, at the first submission that runs it, and keeps:
///   each of `jobs`' kernels (and a product's kernels for longer runs), and of `apart`'s, which are no
///   job's, dispatched with no workgroups, which runs nothing and makes that room as a run would. The
///   attention's kernels, whose jobs are made with the shared buffers, are not among them; on this PC
///   they put nothing aside (`kbench isascan`).
/// - Command memory for KEYHOLE_POOLS of wgpu's encoders (POOLS by default): the driver gives each
///   encoder a block of it at its first command buffer and keeps it, and wgpu keeps every encoder it
///   made for the next command buffers (`Gpu::make_pools`).
fn made_ahead<'a>(gpu: &Gpu, pipes: &[ComputePipeline], jobs: impl Iterator<Item = &'a Job>, apart: &'a [(usize, BindGroup)]) {
    let before = gpu.vram();
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        let runs = jobs.flat_map(|j| std::iter::once((j.kernel, &j.bind)).chain(j.batch.iter().flatten().map(|(_, kernel, bind, _)| (*kernel, bind))));
        for (kernel, bind) in runs.chain(apart.iter().map(|(kernel, bind)| (*kernel, bind))) {
            pass.set_pipeline(&pipes[kernel]);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups(0, 1, 1);
        }
    }
    gpu.submit([enc.finish()]);
    gpu.wait();
    let scratch = gpu.vram();
    let pools = std::env::var("KEYHOLE_POOLS").ok().and_then(|n| n.parse().ok()).unwrap_or(if gpu.reels { REEL_POOLS } else { POOLS });
    gpu.make_pools(pools);
    if let (Some((_, a)), Some((_, b)), Some((_, c)), true) = (before, scratch, gpu.vram(), std::env::var_os("KEYHOLE_TIMES").is_some()) {
        println!("  VRAM made ahead for what a session's first requests take: {:.1} MB for the kernels' registers put aside, {:.1} MB for {pools} encoders' commands", (b as f64 - a as f64) / 1e6, (c as f64 - b as f64) / 1e6);
    }
}

/// The encoders whose command memory the load makes (`made_ahead`), unless KEYHOLE_POOLS says.
/// In a session of Qwen4-35B-A3B's 4-bit-experts file as the app loads it (a read of 30,413 tokens, a
/// reply of 1,500, a new conversation, a read of 73,727), the engine's VRAM grew by 178 MB after a
/// load that made 80 and by 43 MB after one that made 110 (results/placement.md).
const POOLS: usize = 110;

/// The same where written runs go past wgpu's recording (crate::reel), a run in one of its encoders: a prompt's
/// pieces, the head's steps and the moves are left.
const REEL_POOLS: usize = 30;

/// The longest piece a prompt is read in where the command names none, exactly and in 16 bits (mma::rounded): there 1,280 positions were 1.4 to 2.3% faster,
/// for 114 experts of VRAM. Which of them holds is known once the card is.
const PIECE: [usize; 2] = [1024, 1280];

impl Qwen4 {
    /// Loads the model (given any of its files): every fixed weight into VRAM with room for `ctx`
    /// positions of keys and values and for batches of `batch_max` positions; then the experts
    /// `warm` used most into VRAM, as many as its budget leaves room for beside the rest, less
    /// MARGIN, and at most `vram_bytes` of them; and those it used last into `ram_bytes` of RAM.
    pub fn open(path: &Path, warm: &Trace, vram_bytes: f64, ram_bytes: usize, ctx: usize, batch_max: usize) -> io::Result<Qwen4> {
        Qwen4::open_with(path, warm, vram_bytes, ram_bytes, ctx, Some(batch_max), None, true, None)
    }

    /// `open`, with batches of the length the load takes by itself where `batch_max` is none (`PIECE`), the indexer's
    /// budget set to `budget` positions in place of the file's (2,048),
    /// so that a short prompt exercises the sparse attention (lab/qwen4.py's --top-k); and with
    /// `head`, the file of the head that drafts further tokens, loaded beside the model, the
    /// most drafts a pass of `write` makes with it (`draft`), and the most it copies from the
    /// context (lookup.rs; 0: none).
    #[allow(clippy::too_many_arguments)]
    pub fn open_with(path: &Path, warm: &Trace, vram_bytes: f64, ram_bytes: usize, ctx: usize, batch_max: Option<usize>, budget: Option<usize>, by_worth: bool, head: Option<(&Path, usize, usize)>) -> io::Result<Qwen4> {
        if ctx == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "a context of 0 positions: it takes 1 or more"));
        }
        let mut g = crate::sources::read_model(path)?; // with --ple, the n-gram table from its own file (sources.rs)
        crate::sources::require_table(&g, path)?; // a fine-tune's file without the table, and no --ple: said before anything loads
        let t_open = Instant::now(); // with KEYHOLE_TIMES, the load says where its time went
        // KEYHOLE_FIXED8=FILE: the tensors FILE holds, in their packing, in place of the model file's. FILE is
        // what lab/qfixed8.py copies out of the model's 8-bit file: the 100 tensors every token uses that the
        // 4-bit file holds in IQ4_NL (the mixers' hc_ffn_down_inject and hc_ffn_up, the output mixer's two, the
        // n-gram layer's ple_key and ple_value), in Q8_0, 0.18 GB more of VRAM. Each is computed by the product of
        // its packing; the experts stay as the file has them. The output moves, towards the 8-bit file's
        // (results/files.md). Unset or 0, nothing here changes.
        if let Some(file) = std::env::var_os("KEYHOLE_FIXED8").filter(|f| !f.is_empty() && f != "0") {
            let side = gguf::read(Path::new(&file)).map_err(|e| io::Error::new(e.kind(), format!("KEYHOLE_FIXED8: {e}")))?;
            let (held, before) = (side.tensors.len(), g.tensors.len());
            let taken = g.take(side, |name, _, _| !name.contains("_exps."));
            assert!(taken == held && g.tensors.len() == before, "KEYHOLE_FIXED8: {} of the {held} tensors in {} are not tensors of this model but its experts", held - taken, Path::new(&file).display());
            println!("KEYHOLE_FIXED8: {taken} tensors from {}", Path::new(&file).display());
        }
        // KEYHOLE_MIX with `fixed` (store.rs, `mix`): of the tensors but the experts, those that the
        // other file of the model packs otherwise are that file's, read from it and computed by the
        // product of its packing. For measuring; without it nothing here changes.
        if let Some((other, true, _)) = crate::store::mix() {
            let taken = g.take(gguf::read(&other)?, |name, own, theirs| own.typ != theirs.typ && !name.contains("_exps."));
            println!("KEYHOLE_MIX: {taken} tensors but the experts from {}, as it packs them", other.display());
        }
        // A tensor the load reads whole (`load`) from a file of the model other than the embedding's is read from its own
        // file (`Gguf::bytes`): a split made otherwise than the catalog's, whose files keep every such tensor with the
        // embedding. The catalog's files have none, so nothing changes for them.
        if let Some(home) = g.tensors.get("token_embd.weight").map(|t| t.file.clone()) {
            let elsewhere: Vec<String> = g.tensors.iter().filter(|(name, t)| t.file != home && !name.contains("_exps.") && name.as_str() != crate::sources::PLE).map(|(name, _)| name.clone()).collect();
            g.taken.extend(elsewhere);
        }
        // Packings the load has no product for where a tensor is (a fine-tune's F16, a Q4_K_M file's K-quant mixers):
        // repacked in Q8_0 as they load (fit.rs). Nothing for the catalog's files.
        let blocks_less_head = g.ints.get("qwen4exp.block_count").map_or(0, |&n| n as usize).saturating_sub(g.ints.get("qwen4exp.nextn_predict_layers").map_or(0, |&n| n as usize));
        let fitted = super::fit::fit(&mut g, blocks_less_head)?;
        if let Some(line) = super::fit::said(&fitted) {
            println!("{line}");
        }
        // KEYHOLE_LORA=FILE: a LoRA adapter, merged into the tensors it names as they load (lora.rs), each kept in
        // its own packing: the same bytes a tensor, so that nothing after the load changes but those weights. A
        // tensor that KEYHOLE_FIXED8 also names is the side file's, with the adapter merged into it. Refused here,
        // before the load, is all lora.rs refuses, and a tensor read from KEYHOLE_IQ4's copies (`load_copy`), which
        // are taken as they are. Unset or 0, nothing here changes.
        if let Some(file) = std::env::var_os("KEYHOLE_LORA").filter(|f| !f.is_empty() && f != "0") {
            let lora = crate::lora::Adapter::open(Path::new(&file), &g)?;
            if let Some(dir) = std::env::var_os("KEYHOLE_IQ4").filter(|dir| !dir.is_empty() && dir != "0") {
                if let Some(name) = lora.names().find(|name| Path::new(&dir).join(format!("{name}.bin")).exists()) {
                    return Err(io::Error::other(format!("KEYHOLE_LORA: {}: names {name}, which KEYHOLE_IQ4 reads from its copy in {}: the adapter is not merged into those", Path::new(&file).display(), Path::new(&dir).display())));
                }
            }
            // A tensor it names that the file holds in a K-quant is taken in Q8_0, the adapter added (lora.rs, `promote`):
            // the engine computes it by the product of that packing, as the files that hold it in Q8_0 have it.
            let more: usize = lora.promoted().map(|(name, &stored)| {
                let t = g.tensors.get_mut(name).expect("a tensor the adapter was held against");
                let before = t.bytes();
                t.typ = gguf::Q8_0;
                g.promoted.insert(name.clone(), stored);
                t.bytes() - before
            }).sum();
            if more > 0 {
                println!("KEYHOLE_LORA: {} tensors the file holds in K-quants taken in Q8_0 to merge the adapter into: {:.0} MB more", g.promoted.len(), more as f64 / 1e6);
            }
            g.lora = Some(lora);
        }
        g.readable()?; // a tensor of a type the engine does not read, named here and not part way through the load
        if head.is_some() {
            super::draft::check_floors()?; // the head's floors as KEYHOLE_SURE and the others set them, or the variable named
        }
        // What the load reads of the file, checked from its header before the RAM is locked and the GPU opened (shape.rs): a
        // file that falls short is refused here, named with what it lacks, and not part way through the load. So is a
        // warm-up trace of another model.
        let shape = super::shape::check(&g, path)?;
        shape.takes(warm).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let ram_given = ram_bytes;
        let ram_bytes = super::kvram::ram_left(&g, ctx, ram_bytes)?; // KEYHOLE_KVRAM: less the keys' pool
        let mut store = Store::open(path, ram_bytes, None)?;
        // A batch's layer needs RAM for its own experts and the next layer's read ahead at once
        // (`cpu_layer`), and what RAM keeps after a batch counts on two layers' room.
        if store.slots < 2 * store.experts {
            return Err(io::Error::other(format!("RAM for {} experts is too little: a batch needs room for two layers' ({}, {:.2} GB)", store.slots, 2 * store.experts, (2 * store.experts * store.expert_bytes()) as f64 / 1e9)));
        }
        // Every setting and tensor these read, and the shapes the kernels are written for (docs/qwen4exp.md section 3),
        // `shape::check` has found in the file above: what they would panic at is not there to find.
        let tensor = |name: &str| g.tensors.get(name).unwrap_or_else(|| panic!("the model file has no tensor {name}, which shape::check found"));
        let key = |name: &str| format!("qwen4exp.{name}");
        let int = |name: &str| *g.ints.get(&key(name)).unwrap_or_else(|| panic!("the model file has no {}, which shape::check found", key(name))) as usize;
        let array = |name: &str| g.arrays.get(&key(name)).unwrap_or_else(|| panic!("the model file has no {}, which shape::check found", key(name))).clone();
        let float = |name: &str| *g.floats.get(&key(name)).unwrap_or_else(|| panic!("the model file has no {}, which shape::check found", key(name)));
        let embd = tensor("token_embd.weight");
        let (d, vocab) = (embd.dims[0] as usize, embd.dims[1] as usize);
        // A file that holds its drafting head as a last layer (Qwen4-35B-A3B's: `nextn_predict_layers` 1, its layer 40)
        // counts that layer among its blocks: it is not a layer of the model. Flash-Next's files have no such key.
        let layers = shape.layers;
        let exps = &tensor("blk.0.ffn_gate_exps.weight").dims;
        let (ff, experts, used) = (exps[1] as usize, exps[2] as usize, int("expert_used_count"));
        let (heads, kv, dim) = (int("attention.head_count"), int("attention.head_count_kv"), int("attention.key_length"));
        let (keys, values, dk) = (int("ssm.group_count"), int("ssm.time_step_rank"), int("ssm.state_size"));
        let (streams, low) = (int("hyper_connection.count"), int("hyper_connection.low_rank"));
        let eps = float("attention.layer_norm_rms_epsilon");
        if (store.layers, store.experts, store.per_token, store.cols, store.ff) != (layers, experts, used, d, ff) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: the experts' tensors are {} layers of {} experts, {} a token, {} by {}, and the file's settings and embedding say {layers} of {experts}, {used}, {d} by {ff}: it is not a complete Qwen4-35B-A3B or Qwen3.8-Flash-Next file", path.display(), store.layers, store.experts, store.per_token, store.cols, store.ff)));
        }
        let ple_layer = array("ple.layers")[0] as usize;
        let rows_table = tensor("per_layer_token_embd.weight");
        if crate::sources::ple().is_some() {
            println!("  the n-gram (engram, PLE) table from {} ({}, {:.2} GB), given with --ple", rows_table.file.display(), gguf::type_name(rows_table.typ), rows_table.bytes() as f64 / 1e9);
        }
        let ngram = Ngram {
            multipliers: array("ple.layer_multipliers"),
            sizes: array("ple.head_vocab_sizes"),
            offsets: array("ple.head_offsets"),
            per: int("ple.heads_per_ngram"),
            width: int("embedding_length_per_layer_input"),
            reset: int("ple.eos_token_id") as u32,
            table: rows_table.offset,
            typ: rows_table.typ,
        };
        // The embedding's rows and the n-gram rows are read from their files: one file (Flash-Next's second), or two
        // (Qwen4-35B-A3B's n-gram table is its second file alone), each then with readers of its own.
        let row_reads = RowReads::new(&embd.file)?;
        let ngram_reads = (rows_table.file != embd.file).then(|| RowReads::new(&rows_table.file)).transpose()?;
        // The embedding table that KEYHOLE_TABLE=1 keeps in RAM, read while the rest loads, not by the first prompt (`embed_table`).
        if std::env::var_os("KEYHOLE_TABLE").is_some_and(|v| v == "1") {
            row_reads.span_ahead(embd.offset, embd.bytes());
        }
        // The indexer (section 7): 4 query heads and a key of 128, blocks of 4 positions, of which
        // it keeps the budget's (512 blocks); IDX_SELECT holds the scores of up to 12,288 blocks.
        let blocks = budget.unwrap_or(int("attention.indexer.top_k")) / 4;
        if blocks == 0 {
            return Err(io::Error::other("the indexer's budget holds no block of 4 positions: --top-k 4 at least"));
        }
        let mut file = File::open(&embd.file)?;
        let mut gpu = Gpu::new().map_err(io::Error::other)?;
        let batch_max = batch_max.unwrap_or(PIECE[crate::mma::rounded::wanted() as usize]);
        // An integrated GPU's memory is the machine's RAM, so on Linux the driver's VRAM budget and
        // the store's RAM are one pool, whatever --vram-gb caps the experts at (no cap by default).
        // Where the two together are more than the RAM the machine has free now (/proc/meminfo's
        // MemAvailable), the load is said so first: oversubscription there was seen as a driver
        // allocation failure and as the process ending without a line of its own, beside another
        // program holding a model. A discrete card's VRAM is its own, and is not warned about.
        #[cfg(target_os = "linux")]
        if gpu.integrated {
            let free = std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| m.lines().find_map(|l| l.strip_prefix("MemAvailable:")).and_then(|v| v.split_whitespace().next()).and_then(|v| v.parse::<u64>().ok())).map(|kb| kb * 1024);
            if let (Some((budget, _)), Some(free)) = (gpu.vram(), free) {
                if budget + ram_bytes as u64 > free {
                    eprintln!("this integrated GPU's memory is the machine's RAM: a VRAM budget of {:.1} GB and {:.1} GB of expert RAM against {:.1} GB free now. Less --ram-gb, or the other programs holding memory ended first, loads more surely.", budget as f64 / 1e9, ram_bytes as f64 / 1e9, free as f64 / 1e9);
                }
            }
        }
        // While the model loads, buffers of 1 to 32 MiB on memory of their own (Gpu::storage): in
        // wgpu's blocks of the next power of two this model's lost VRAM that holds experts instead.
        gpu.own = true;
        // The shapes of this load's kernels, a step's, a short run's, a read's and the VRAM experts' (crate::tune): this
        // card's tune, its family's built-in set, its maker's, or the switches': chosen before the first of them is made.
        let dims = crate::tune::sources::Dims::of(&g, gpu.registers);
        let chosen = crate::tune::for_load(&crate::tune::Card::of(&gpu), &g, &store.kinds, &crate::tune::limits(&gpu), &|part, entry| crate::tune::sources::hash(&dims, part, entry)).map_err(io::Error::other)?;
        // A new tune's crash marker (tune/file.rs) goes once this load and its first run are done (the end of this
        // function), and where the load ends in an error of its own before them (`marked` dropped).
        let crate::tune::Chosen { set, state: tune_state, note, said, marked, .. } = chosen;
        // Two sets of shapes where `engine tune` asks for them (twin.rs): both sets' kernels are made, and every job that
        // differs in the second holds its other self beside it. What holds kernels beyond the jobs is left out then.
        let (set, twin) = match crate::tune::take_twin() {
            Some([first, second]) => (set.merged(&first), Some(set.merged(&second))),
            None => (set, None),
        };
        if let Some(note) = &note {
            println!("{note}");
        }
        if let Some(said) = &said {
            println!("  {said}");
        }
        if let Some(read) = set.read.as_ref().filter(|r| !r.is_empty()) {
            println!("  a read's kernels that compute several rows from each fetch of the input (KEYHOLE_READ_SHAPES=0: as built): {read}");
        }
        if let Some([gate, down]) = set.many.shapes().filter(|_| !store.kinds.is_empty()) {
            println!("  a piece's K-quant experts by expert a thread a row, each pair's input read once for a subgroup (KEYHOLE_KQ_MANY=0: the read's shapes): gate and up {gate}, down {down}");
        }
        if let Some(t) = &twin {
            if let Some(why) = t.too_large(&gpu.device.limits(), gpu.wave > 0) {
                return Err(io::Error::other(format!("the second set of shapes: {why}")));
            }
            let by_expert = |r: Option<&crate::kquant_reads::Asked>| (r.and_then(|r| r.of("gate", d)), r.and_then(|r| r.of("down", ff)), r.and_then(|r| r.built));
            if by_expert(set.read.as_ref()) != by_expert(t.read.as_ref()) {
                return Err(io::Error::other("the second set of shapes has other experts by expert than the first (gate, down or built of the read shapes)"));
            }
            if super::kvram::asked(ctx).is_some() || super::pairs::asked() || super::draft::guessing() {
                return Err(io::Error::other("two sets of shapes in one load take KEYHOLE_GUESS=0, and neither KEYHOLE_KVRAM nor KEYHOLE_PAIRS"));
            }
            println!("  a second set of kernel shapes, run in turn with the first: {}", t.texts().iter().filter(|t| !t.is_empty()).cloned().collect::<Vec<_>>().join("; "));
        }
        let sets: Two<&crate::tune::Set> = [&set, twin.as_ref().unwrap_or(&set)];
        let two = twin.is_some();
        if gpu.mma && crate::mma::way().placed && sets.iter().any(|s| s.placed.names_held()) {
            crate::mma::held::holds(&gpu); // a tune names one of those kernels (crate::mma::held_in)
        }
        let (output, binding) = (tensor("output.weight").bytes() as u64, gpu.device.limits().max_storage_buffer_binding_size as u64);
        if output > binding {
            return Err(io::Error::other(format!("{}: its output matrix takes {output} bytes, and this GPU binds {binding} at most to a kernel: it cannot run this file", path.display())));
        }

        // Pipelines.
        let (dd, inject) = (streams * d, streams);
        let f = |v: usize| v as f64;
        let (mut pipes, mut kinds, mut labels): (Vec<wgpu::ComputePipeline>, Vec<&'static str>, Vec<String>) = (vec![], vec![], vec![]);
        let matrix_units = gpu.mma;
        // A chain's draft steps recorded past wgpu's checks (crate::reel): where a shape says so, and on AMD's cards, by this rule
        // and not by their shapes, so that a tune made with those stands. KEYHOLE_CHAIN_RAW=0, 1: on none, on any.
        let raw_chain = head.is_some() && std::env::var("KEYHOLE_CHAIN_RAW").map_or(set.step.raw_chain() || gpu.vendor == 0x1002, |v| v != "0");
        let mut known: std::collections::HashMap<(&'static str, String, String), usize> = Default::default(); // a kernel asked for twice is one
        let texts: std::cell::RefCell<Vec<(String, Vec<(&'static str, f64)>)>> = Default::default(); // [pipeline]: each kernel's source and constants, for the kernels made of two (`joined_runs`)
        // [a product's kernel in 16 bits (mma::rounded), the one of the same product that takes its input as 16-bit floats, its grid].
        let halves_of: std::cell::RefCell<Vec<(usize, usize, [u32; 3])>> = Default::default();
        let mut make = |kind: &'static str, (source, constants): (String, Vec<(&'static str, f64)>)| {
            let key = (kind, source.clone(), format!("{constants:?}"));
            if let Some(&kernel) = known.get(&key) {
                return kernel;
            }
            // A kernel the engine writes as SPIR-V for the card's matrix units comes as its marker (mma::marker).
            let pipe = match crate::mma::from_marker(&source) {
                Some((words, Some(like))) => gpu.spirv_kernel_on(&words, &pipes[like].get_bind_group_layout(0)),
                Some((words, None)) => gpu.spirv_kernel(&words, crate::mma::uniforms(&source)),
                None if source.starts_with(crate::kquant_shared::BY_SUBGROUP) => crate::kquant_shared::kernel(&gpu, &source, &constants),
                None if crate::kquant_reads::uncleared(&source) => gpu.kernel_as(&source, &constants, false),
                None => gpu.kernel(&source, &constants),
            };
            // Its name in the times (KEYHOLE_TIMES=3): its constants, or for a kernel written for the units its marker.
            let label = if source.starts_with("mma ") { source.clone() } else { format!("{constants:?}") };
            (pipes.push(pipe), kinds.push(kind), labels.push(label));
            texts.borrow_mut().push((source.clone(), constants.clone()));
            let this = pipes.len() - 1;
            known.insert(key, this);
            if let Some((source, grid)) = crate::mma::rounded::halved_marker(&source) {
                (pipes.push(crate::mma::rounded::kernel(&gpu, &source).expect("a marker")), kinds.push(kind), labels.push(source.clone()));
                texts.borrow_mut().push((source, vec![]));
                halves_of.borrow_mut().push((this, this + 1, grid));
            }
            this
        };
        // A product's kernels, as product() makes them: a Q8_0 row of `cols` is cols / 4 words, an IQ4_NL one cols / 8.
        let (q8_, iq4_, small) = ("Q8_0 products", "IQ4_NL products", "norms and gates");
        // With the card's matrix units, a Q8_0 product has a long piece's kernel on them as well (crate::mma).
        // `q8_in`: its rows from element `at` on of a position's row of `row` elements (qwen4.rs `q8_product`).
        let q8_in = |make: &mut _, rows: usize, cols: usize, row: usize, at: usize| -> Two<Product> {
            let first = q8_product(make, sets[0], matrix_units, rows, cols, row, at);
            [first, if two { q8_product(make, sets[1], matrix_units, rows, cols, row, at) } else { first }]
        };
        let q8 = |make: &mut _, rows: usize, cols: usize| q8_in(make, rows, cols, rows, 0);
        let iq4 = |make: &mut _, rows: usize, cols: usize| -> Two<Product> { [product(make, iq4_, k::iq4, rows, cols, k::period(cols / 8)); 2] };
        let qkvz = (2 * keys + 2 * values) * dk; // the rows of attn_qkv_gate: q, k, v, z
        let row = qkvz + 2 * values; // the linear attention's projection of a position: q, k, v, z, b, a
        let channels = (2 * keys + values) * dk; // q, k and v: what the convolution takes
        let qkv_row = 2 * heads * dim + 2 * kv * dim;
        let four = sets.map(|s| s.step.number("back").is_some());
        let moe_back = |four: bool| if four { k::after_moe_four(d) } else { None }.or_else(|| k::after_moe_at(d)).unwrap_or_else(k::after_moe);
        let mixer_back = |four: bool| if four { k::after_mixer_four(d) } else { None }.or_else(|| k::after_mixer_at(d)).unwrap_or_else(k::after_mixer);
        let first = four.map(|four| make(small, (moe_back(four), vec![("D", f(d)), ("EPS", eps), ("FIRST", 1.0), ("GATE", f(experts))])));
        let after_moe = four.map(|four| make(small, (moe_back(four), vec![("D", f(d)), ("EPS", eps), ("FIRST", 0.0), ("GATE", f(experts))])));
        let after_mixer = four.map(|four| make(small, (mixer_back(four), vec![("D", f(d)), ("EPS", eps)])));
        let fetch = make(small, (k::fetch(), vec![]));
        // Parts of a token mixer's output product (`fetches`): from byte 0 or FETCH_SEL on, so many.
        let [fetch_out, fetch_sel, fetch_cls, fetch_in] = [(0, FETCH_OUT), (0, FETCH_SEL), (FETCH_SEL, FETCH_CLS), (0, FETCH_IN)].map(|(from, count)| make(small, (k::fetch(), vec![("FROM", f(from / 16)), ("COUNT", f(count / 16))])));
        let attn_down = q8(&mut make, low + inject, dd);
        let attn_up = q8(&mut make, dd, low);
        // The tensors one file of the model holds in IQ4_NL and another in Q8_0 (the mixers'
        // hc_ffn_down_inject and hc_ffn_up, the output mixer's two, the n-gram layer's ple_key
        // and ple_value; and the experts, store.rs): their products are of the type the file has.
        let typ = |name: &str| tensor(name).typ;
        let (ffn_down_t, ffn_up_t, out_down_t, ple_t) = (typ("blk.0.hc_ffn_down_inject.weight"), typ("blk.0.hc_ffn_up.weight"), typ("output_hc_down.weight"), typ(&format!("blk.{ple_layer}.ple_key.weight")));
        // unsloth's files (docs/quants.md) hold some fixed weights in K-quants or IQ4_XS: the linear
        // attention's attn_qkv_gate (its product then writes the row's first part, and
        // ssm_beta_alpha's in Q8_0 the rest, as KEYHOLE_IQ4's copies do), the mixers' up products
        // (then the three kernels the fused one stands for, for every run), the output matrix. Their
        // products' kernels by packing (quants.rs); the other files have none.
        let kq_of = |name: &str| super::quants::kind_of(&g, name);
        let mut qkvz_kinds: Vec<crate::kquants::Kq> = (0..layers).filter_map(|l| kq_of(&format!("blk.{l}.attn_qkv_gate.weight"))).collect();
        qkvz_kinds.dedup();
        // Whether such a matrix lies turned in VRAM (kquant_kernels::turn), its kernels then written for that: the same bits.
        let turning = crate::kquant_kernels::turning(gpu.vendor, gpu.device_id, matrix_units);
        let turned = |kind: crate::kquants::Kq| turning && crate::kquant_kernels::turns(kind, qkvz, d);
        if qkvz_kinds.iter().any(|&kind| turned(kind)) {
            println!("  the linear attention's input matrices in Q5_K turned in VRAM, a unit of 64 rows side by side (KEYHOLE_TURN=0: in the file's order)");
        }
        let qkvz_k: Vec<(crate::kquants::Kq, Two<super::quants::KProduct>)> = qkvz_kinds.into_iter().map(|kind| (kind, both(two, |i| super::quants::kproduct_lying(&mut make, sets[i], kind, qkvz, d, row, 0, matrix_units, turned(kind), None)))).collect();
        let ba8 = (!qkvz_k.is_empty()).then(|| [product(&mut make, q8_, move |r, t| k::into(k::q8(r, t), row, qkvz), row - qkvz, d, k::period(d / 4)); 2]);
        let [attn_mixed, ffn_mixed]: [Two<Option<Vec<(usize, usize, [u32; 3])>>>; 2] = ["blk.0.hc_attn_up.weight", "blk.0.hc_ffn_up.weight"].map(|name| match kq_of(name) {
            Some(kind) => both(two, |i| super::quants::kmixer_up(&mut make, sets[i], kind, d, low, inject)),
            None => [None, None],
        });
        // KEYHOLE_MMA_UP=0: a long piece's up products of the mixers (8,192 rows of 256 weights) stay off the matrix units,
        // on the batch's kernel or on the shader's kernel of the product and the mixer's output in one (`kmixer_long`), with
        // a step's bits: on an RX 7900 GRE a read of 16,384 tokens then went at 1,928.30 tok/s for 1,906.81 and the read of
        // 100,000 at 1,912.09 for 1,887.96. On RDNA3's cards they are off the units without it since, in a long piece's own
        // kernel in f32 (mma::floats), faster than the batch's; other cards' units keep them (results/reading.md).
        let up_on_units = !std::env::var_os("KEYHOLE_MMA_UP").is_some_and(|v| v == "0");
        let [attn_up_k, ffn_up_k] = [("blk.0.hc_attn_up.weight", &attn_mixed), ("blk.0.hc_ffn_up.weight", &ffn_mixed)].map(|(name, mixed)| kq_of(name).map(|kind| (kind, both(two, |i| super::quants::kproduct(&mut make, sets[i], kind, dd, low, dd, 0, matrix_units && up_on_units, mixed[i].as_deref())))));
        // A batch's pieces compute a mixer's up product and the mixer's output in one kernel where the load has one (quants.rs
        // `kmixer_long`, `q8_mixer_long`), in the place of the product's kernel and `combine`.
        let [attn_long, ffn_long]: [Two<super::quants::KMixed>; 2] = [("blk.0.hc_attn_up.weight", gguf::Q8_0), ("blk.0.hc_ffn_up.weight", ffn_up_t)].map(|(name, t)| match kq_of(name) {
            Some(kind) => both(two, |i| super::quants::kmixer_long(&mut make, sets[i], kind, d, low, matrix_units && up_on_units, &gpu.device.limits())),
            None if t == gguf::Q8_0 => both(two, |i| super::quants::q8_mixer_long(&mut make, sets[i], d, low, matrix_units)),
            None => [Default::default(); 2],
        });
        let logits_k = kq_of("output.weight").map(|kind| (kind, both(two, |i| super::quants::kproduct(&mut make, sets[i], kind, vocab, d, vocab, 0, false, None))));
        let out_up_t = typ("output_hc_up.weight");
        assert!(out_up_t == ffn_up_t || ffn_up_k.is_some() || out_up_t == gguf::BF16, "output_hc_up is of another type than hc_ffn_up, and one product serves both");
        assert!(kq_of("output_hc_up.weight").is_none(), "output_hc_up in a K-quant, whose output mixer has no fused kernel");
        let bf16_in = |make: &mut _, kind: &'static str, rows: usize, cols: usize, row: usize, at: usize| -> Two<Product> {
            let first = bf16_product(make, sets[0], kind, rows, cols, row, at);
            [first, if two { bf16_product(make, sets[1], kind, rows, cols, row, at) } else { first }]
        };
        let bf16 = |make: &mut _, kind: &'static str, rows: usize, cols: usize| bf16_in(make, kind, rows, cols, rows, 0);
        let by_type = |make: &mut _, typ: u32, rows: usize, cols: usize| match typ {
            gguf::Q8_0 => q8(make, rows, cols),
            gguf::IQ4_NL => iq4(make, rows, cols),
            gguf::BF16 => bf16(make, "BF16 products", rows, cols), // unsloth's files' ple_key and ple_value (docs/quants.md)
            t => panic!("a mixer's or the n-gram layer's tensor in {} where the engine reads IQ4_NL, Q8_0 or BF16", gguf::type_name(t)),
        };
        let ffn_down = by_type(&mut make, ffn_down_t, low + inject, dd);
        let up_iq4 = by_type(&mut make, if ffn_up_k.is_some() { out_up_t } else { ffn_up_t }, dd, low); // hc_ffn_up and output_hc_up
        let out_down = by_type(&mut make, out_down_t, low, dd);
        let lowrank = make(small, (k::lowrank(), vec![("LOW", f(low)), ("INJECT", f(inject)), ("ROW", f(low + inject))]));
        let combine = make(small, (k::combine(), vec![("D", f(d))]));
        // A long piece's mixers with 16-bit floats between their kernels (KEYHOLE_READ16, mma::rounded::mixer): the attention's and the feed-forward's down and
        // up products; the write-backs that leave such (the first layer's, a layer's after the MoE, after the token mixer), the low-rank step, and the kernels
        // that make other products' inputs so, by their width.
        let mixers16 = {
            use crate::mma::{rounded, Codes};
            let attn = attn_up_k.map_or(Some(Codes::Q8), |(kind, _)| Some(Codes::of(kind)));
            let ffn = ffn_up_k.map_or((ffn_up_t == gguf::Q8_0).then_some(Codes::Q8), |(kind, _)| Some(Codes::of(kind))).filter(|_| ffn_down_t == gguf::Q8_0);
            [attn, ffn].map(|codes| codes.filter(|_| matrix_units && !two).and_then(|codes| rounded::mixer(codes, d, low, inject)).map(|m| m.map(|(marker, grid)| (make(q8_, (marker, vec![])), grid))))
        };
        let backs16 = (k::after_moe_four(d).zip(k::after_mixer_four(d)).filter(|_| mixers16.iter().any(|m| m.is_some()))).map(|(moe, mixer)| {
            let constants = |first: Option<f64>| [vec![("D", f(d)), ("EPS", eps)], first.map_or(vec![], |first| vec![("FIRST", first), ("GATE", f(experts))])].concat();
            [(&moe, Some(1.0)), (&moe, Some(0.0)), (&mixer, None)].map(|(kernel, first)| make(small, (crate::mma::rounded::back_halved(kernel), constants(first))))
        });
        let mixers16 = mixers16.map(|m| m.filter(|_| backs16.is_some()));
        let read16 = matrix_units && !two && crate::mma::rounded::wanted();
        let lowrank16 = read16.then(|| make(small, (crate::mma::rounded::lowrank(), vec![("LOW", f(low)), ("INJECT", f(inject)), ("PARTS", f(crate::mma::rounded::PARTS as usize))])));
        let halvers: Vec<(usize, usize)> = [d, values * dk, heads * dim].into_iter().filter(|_| read16).map(|wide| (wide, make(small, (crate::mma::rounded::halve(), vec![("ROW", f(wide / 4)), ("TABLES", 0.0), ("TILED", 1.0)])))).collect();
        // A mixer's low-rank step, up product and output in one kernel for a step and a short run
        // (k::mixer_up, `mixed` below), by the up product's format: hc_attn_up's, hc_ffn_up's, and
        // output_hc_up's (the same format but in unsloth's files, no inject rows). A batch's piece
        // keeps the three kernels.
        let up_format = |t: u32| match t {
            gguf::IQ4_NL => ("iq4", iq4_),
            gguf::BF16 => ("bf", "BF16 products"), // output_hc_up in ISTA-DASLab's files
            _ => ("q8", q8_),
        };
        let [fused_attn, fused_ffn, fused_out] = [(gguf::Q8_0, inject), (ffn_up_t, inject), (out_up_t, 0)].map(|(t, inject)| {
            let (form, kind) = up_format(t);
            mixer_up(&mut make, kind, form, d, low, inject)
        });
        let linear_in = q8(&mut make, row, d);
        // The recurrent layers' state in as many copies as a pass has positions to take back to (k::RING).
        let draft = head.map_or(0, |(_, draft, _)| draft.min(draft::MOST));
        let copied = head.map_or(0, |(_, _, copied)| copied.min(COPIED - 1));
        let copies = draft.max(copied) + 1;
        // A step's and a run of up to 4 positions' delta rule with each head's rows among four
        // threads a column (k::delta_relay; KEYHOLE_RELAY=0: a step's DELTA and a run's
        // k::delta_runs, as before): the same bits.
        // Runs of 5 to 8 positions take the relay too (KEYHOLE_RELAY_SHORT=0:
        // k::delta_runs, as before): the same bits (`kbench rewrites delta`, runs of 5 and 8).
        let relay = std::env::var_os("KEYHOLE_RELAY").is_none_or(|v| v != "0");
        let relay_short = std::env::var_os("KEYHOLE_RELAY_SHORT").is_none_or(|v| v != "0");
        // A run writes the state of its last position alone, and where a draft is refused the
        // positions kept are walked again from the copy the run started from (k::delta_relay_once,
        // k::delta_replay, qwen4/replay.rs; KEYHOLE_REPLAY=0: every position's copy, as before):
        // with the relay for every short run, more than one copy, and a checking run in one piece
        // (KEYHOLE_HALVES=0), whose halves would each move the copies on as a run of its own. The
        // state is then held in two copies, the one a run starts from and the one it writes (k::ring),
        // and the VRAM of the others goes to the experts; the convolution's window keeps its ring.
        let one_copy = relay
            && relay_short
            && copies > 1
            && std::env::var_os("KEYHOLE_HOIST").is_none_or(|v| v != "0")
            && std::env::var_os("KEYHOLE_REPLAY").is_none_or(|v| v != "0")
            && std::env::var("KEYHOLE_HALVES").is_ok_and(|v| v.parse::<usize>() == Ok(0));
        // A short run's convolution in its delta rule's kernel (k::delta_relay_conv), and the window in a copy more, so that
        // no run writes the one it reads. KEYHOLE_CONV_IN=0: a kernel each, as before.
        let conv_in = one_copy && std::env::var_os("KEYHOLE_CONV_IN").is_none_or(|v| v != "0");
        // The longest run that goes as a step does (SHORT), of COPIED positions where each leaves a copy of the state.
        // KEYHOLE_RUN=8: of 8, as before.
        let longest_run = std::env::var("KEYHOLE_RUN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(SHORT).clamp(COPIED, SHORT);
        let longest_run = if conv_in { longest_run } else { COPIED };
        let copies = if conv_in { longest_run + 1 } else { copies };
        let conv = make("convolution", (k::conv(), vec![("CHANNELS", f(channels)), ("ROW", f(row)), ("COPIES", f(copies))]));
        // Runs of conv_long_from() positions or more (512, a prompt's long pieces) convolve a thread a channel and position
        // (k::conv_long), then write the state's copies (k::conv_ring): every word of k::conv's. KEYHOLE_CONV_LONG=0: never.
        let conv_long = super::conv_long_from().map(|from| {
            let constants = vec![("CHANNELS", f(channels)), ("ROW", f(row)), ("COPIES", f(copies))];
            (from, make("convolution", (k::conv_long(), constants.clone())), make("convolution", (k::conv_ring(), constants)))
        });
        let (held, slot_of) = if one_copy { (2, copies) } else { (copies, 1) };
        let delta_constants = vec![("KEYS", f(keys)), ("VALUES", f(values)), ("EPS", eps), ("SCALE", (1.0 / (dk as f64).sqrt()) as f32 as f64), ("ROW", f(row)), ("COPIES", f(held)), ("SLOT_OF", f(slot_of))];
        // On a chip of 1,024 vector registers a SIMD (RX 5000, 6000 and 7600, Radeon 740M to 890M) the relay's kernels in a form that holds
        // less (qwen4_kernels/delta.rs `hoisted`): the same bits. KEYHOLE_DELTA_FEW=0, 1: on no card, on any.
        let few_registers = relay && k::delta_few_wanted(gpu.registers);
        if few_registers {
            println!("  the linear attention's delta rule in its form for chips with few registers (KEYHOLE_DELTA_FEW=0: as on the others)");
        }
        let (delta, few) = match relay {
            true => {
                let groups = sets.map(|s| s.step.number("delta").unwrap_or(4));
                let form = |groups| match (conv_in, one_copy) {
                    (true, _) => (k::delta_relay_conv(groups, few_registers), [&delta_constants[..], &[("WINDOWS", f(copies))]].concat()),
                    (false, true) => (k::delta_relay_once(groups, few_registers), delta_constants.clone()),
                    (false, false) => (k::delta_relay(groups, few_registers), delta_constants.clone()),
                };
                (groups.map(|groups| make("delta rule", form(groups))), if relay_short { longest_run } else { 4 })
            }
            false => ([make("delta rule", (k::delta(), delta_constants.clone())); 2], 1),
        };
        let replay_kernel = one_copy.then(|| make("delta rule", (k::delta_replay(4, few_registers), delta_constants.clone())));
        let (replay_params, mut replay_binds) = (gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST), vec![]);
        // On AMD's cards a piece's runs past SHORT positions, up to those that go by chunks (below), take the relay too: every
        // word as the kernels before it, k::delta_chunks (KEYHOLE_RELAY_PIECES=0), which hold a column's 128 rows in one
        // thread. A thread then holds more than its registers and the driver puts the rest aside; `kbench deltat`: a piece
        // of 75 positions 107 us a layer for 444, one of 511 680 for 2,975 (an RX 7900 GRE). Other makers' cards keep
        // those until one is measured (KEYHOLE_RELAY_PIECES=1: the relay on any card).
        let relay_pieces = relay && relay_short && std::env::var("KEYHOLE_RELAY_PIECES").map_or(gpu.vendor == 0x1002, |v| v != "0");
        let delta_pieces = relay_pieces.then(|| both(two, |i| make("delta rule", (k::delta_relay(sets[i].step.number("delta").unwrap_or(4), few_registers), delta_constants.clone()))));
        // Without it: runs of more than one position keep each column of the state in registers: the same bits.
        // A prompt's pieces take their norms eight positions at a time (k::delta_pieces; KEYHOLE_NORMS=0: as a short run).
        let pieces = std::env::var_os("KEYHOLE_NORMS").is_none_or(|v| v != "0");
        // The runs of more than SHORT positions by a kernel of their own (k::delta_chunks), and the
        // shorter ones past `few` by k::delta_runs: every word as k::delta_pieces has it, which holds
        // both walks in one kernel. The driver gives a kernel that runs out of registers memory of
        // its own for what it puts aside, and makes the GPU's room for it once, for the kernel that
        // asks for the most, at the first submission that runs it: 688 bytes a thread for
        // delta_pieces, 192 for delta_chunks, 64 for delta_runs (`kbench isa NAME`), and of the
        // engine's VRAM 136 MB at a session's first read with delta_pieces (results/placement.md,
        // "The VRAM a session takes after the load"). KEYHOLE_CHUNKS=0: delta_pieces, as before.
        let apart = pieces && std::env::var_os("KEYHOLE_CHUNKS").is_none_or(|v| v != "0");
        let delta_runs = (!relay_pieces).then(|| make("delta rule", (if pieces && !apart { k::delta_pieces() } else { k::delta_runs() }, delta_constants.clone())));
        let delta_chunks = (apart && !relay_pieces).then(|| make("delta rule", (k::delta_chunks(), delta_constants.clone())));
        // Runs of delta_chunk_from() positions or more (512) compute the delta rule by chunks, many
        // workgroups at once (k::delta_chunk_prep, k::delta_chunk_walk, k::delta_chunk_norm;
        // KEYHOLE_DELTA_CHUNK=0: never), the shorter ones as before. The chunks' numbers go over the
        // projection's q, k and v and U over the convolved v, which nothing reads after the delta rule,
        // so they take no VRAM of their own: where the projection has the room for them.
        let chunked = super::delta_chunk_from().filter(|_| dk == 128 && row % 4 == 0 && values * k::delta_chunk_room(dk) <= (2 * keys + values) * dk);
        let chunked = chunked.map(|from| (from, [k::delta_chunk_prep(), k::delta_chunk_walk(), k::delta_chunk_norm()].map(|source| make("delta rule", (source, delta_constants.clone())))));
        // A long piece's delta rule with the walk on the units (KEYHOLE_READ16, mma::delta16; KEYHOLE_READ16_DELTA=0: not): its prep, its walk and that one's workgroups.
        let delta16 = chunked.filter(|c| read16 && c.0 == crate::mma::from() && std::env::var("KEYHOLE_READ16_DELTA").map_or(true, |v| v != "0")).map(|_| {
            let (marker, groups) = crate::mma::delta16::marker(keys, values, held, slot_of);
            (make("delta rule", (crate::mma::delta16::prep(&k::delta_chunk_prep()), delta_constants.clone())), make("delta rule", (marker, vec![])), groups)
        });
        let linear_out = q8(&mut make, d, values * dk);
        let attn_in = q8(&mut make, qkv_row, d);
        // With KEYHOLE_IQ4=DIR in the environment the two projections into the token mixers,
        // attn_qkv_gate and attn_q, are read from DIR's copies of them in IQ4_NL (lab/qwen4_lossy.py
        // prep; results/quality.md): 944 MB less in VRAM and for a token to read, and not the
        // model's weights. Each projection is then two products into its one row (k::into): the
        // copy's rows, and in Q8_0 the few rows of the tensors beside it (ssm_beta_alpha; attn_k
        // and attn_v). A layer whose copy DIR does not hold keeps its projection as the file has
        // it. Off unless asked for; no gate asks.
        let lean = std::env::var_os("KEYHOLE_IQ4").filter(|dir| !dir.is_empty() && dir != "0").map(|dir| {
            let mut part = |kind, source: fn(usize, usize) -> String, words: usize, rows: usize, row: usize, at: usize| [product(&mut make, kind, move |r, t| k::into(source(r, t), row, at), rows, d, k::period(d / words)); 2];
            let parts = [part(iq4_, k::iq4, 8, qkvz, row, 0), part(q8_, k::q8, 4, row - qkvz, row, qkvz), part(iq4_, k::iq4, 8, 2 * heads * dim, qkv_row, 0), part(q8_, k::q8, 4, 2 * kv * dim, qkv_row, 2 * heads * dim)];
            (std::path::PathBuf::from(dir), parts)
        });
        let mut lighter = 0; // layers whose projection is DIR's copy
        // With KEYHOLE_KV16 in the environment (and not 0) the attention's keys and values are
        // filed as 16-bit floats (k::kv16): half their VRAM, 24.6 KB a position of the context in
        // all, and not the bits without it. Off unless asked for; no gate and no launcher asks.
        let kv16 = std::env::var_os("KEYHOLE_KV16").is_some_and(|v| v != "0");
        let kv_form = |source: String| if kv16 { k::kv16(source) } else { source };
        let kv_floats = ctx * kv * dim / if kv16 { 2 } else { 1 }; // the room of a layer's keys, and of its values
        let prep_source = (kv_form(k::prep()), vec![("HEADS", f(heads)), ("KV", f(kv)), ("EPS", eps)]);
        // (Query heads a thread and a workgroup takes: one, unless a shape was chosen for so many heads, step_shapes.rs.)
        let (scores_own, class_own) = (sets.map(|s| s.step.number(&format!("scores:{heads}x{kv}"))), sets.map(|s| s.step.class(heads, kv)));
        if scores_own.iter().flatten().any(|&own| !k::attend_scores_fit(heads / kv, own)) || class_own.iter().flatten().any(|&(own, ..)| heads / kv % own != 0) {
            return Err(io::Error::other(format!("KEYHOLE_STEP_SHAPES: scores or class takes more heads at once than the {} that read one key head", heads / kv)));
        }
        let scores_source = scores_own.map(|own| (kv_form(own.map_or_else(k::attend_scores, |own| k::attend_scores_by(heads / kv, own))), vec![("HEADS", f(heads)), ("KV", f(kv)), ("BUDGET", f(blocks))]));
        let attend_source = (kv_form(k::attend()), vec![("HEADS", f(heads)), ("KV", f(kv)), ("BUDGET", f(blocks)), ("SHORT", f(SHORT))]);
        let prep = make("attention", prep_source.clone());
        let attend_scores = scores_source.clone().map(|source| make("attention", source));
        let attend = make("attention", attend_source.clone());
        // A batch's piece (more than SHORT positions) attends by a workgroup a position and key head
        // (k::attend_group), so that a key and a value read serve every query head that reads them:
        // every word of ATTEND's. At Qwen4-35B-A3B's shapes kbench took a piece of 1,024 positions at
        // 8,192 from 817 and 820 ms to 662 and 662 up to its picks. KEYHOLE_GROUP=0: ATTEND for every
        // run, as before.
        let grouped = std::env::var_os("KEYHOLE_GROUP").is_none_or(|v| v != "0");
        // With keys and values in 16 bits an RX 7900's kernel of its own, the same words in some half of the time (k::attend16;
        // KEYHOLE_ATTEND16=0: not).
        let group_text = match kv16 && k::attend16_fits(heads / kv, blocks) && k::attend16_wanted(gpu.vendor, gpu.device_id) {
            true => k::attend16(),
            false => kv_form(k::attend_group(heads / kv, 4 * blocks + 3)),
        };
        let group_source = (group_text, vec![("HEADS", f(heads)), ("KV", f(kv)), ("BUDGET", f(blocks))]);
        let attend_group = make("attention", group_source.clone());
        // A step's and a short run's attention by four workgroups a head and position, one a class
        // of ATTEND's threads (k::attend_class), then their sums joined (k::attend_join): every word
        // of ATTEND's. KEYHOLE_CLASS=0: ATTEND, as before.
        let by_class = std::env::var_os("KEYHOLE_CLASS").is_none_or(|v| v != "0");
        let class_source = class_own.map(|own| (kv_form(own.map_or_else(|| k::attend_class(blocks, 32), |(own, ahead, early)| if early { k::attend_class_early(blocks, ahead) } else { k::attend_class_by(blocks, ahead, own) })), vec![("HEADS", f(heads)), ("KV", f(kv)), ("BUDGET", f(blocks))]));
        let attend_class = class_source.clone().map(|source| make("attention", source));
        // KEYHOLE_KVRAM (kvram.rs): the cache's kernels, from the attention's own sources.
        let kv_slots = super::kvram::asked(ctx);
        let key_width = kv * dim * if kv16 { 2 } else { 4 }; // bytes of a position's keys in a layer
        super::kvram::long_check(&gpu.device.limits(), ctx, blocks, kv_slots, key_width)?; // past 262,144 positions: what grows with the context fits the card
        binds(&gpu.device.limits(), ctx, batch_max.clamp(1, ctx), key_width, head.is_some() || kv_slots.is_none())?;
        let kv_kernels = kv_slots.map(|slots| {
            let sources = [prep_source.clone(), scores_source[0].clone(), attend_source.clone(), class_source[0].clone(), group_source.clone()];
            super::kvram::Kernels::make(&mut make, sources, [attend_scores[0], attend, attend_class[0], attend_group], blocks, ctx, slots, 4 * kv * dim * if kv16 { 2 } else { 4 } / 16)
        });
        let attend_join = make("attention", (k::attend_join(), vec![("HEADS", f(heads)), ("KV", f(kv))]));
        let idx_in = bf16(&mut make, "indexer", 5 * 128, d); // the 4 query heads, then the key
        // KEYHOLE_LEND=N: the batch's rows for N positions and pieces of up to N, of which the
        // rows' part past LEND_FROM holds experts while no longer piece runs (module
        // documentation). Only where pieces of LEND_FROM or more are asked for: a command that
        // runs a token at a time, or short batches, is as it was. And only where all the load
        // holds, reckoned before it makes anything (`beside`), and the shared buffers at their
        // least length, as long as their keys, leave MARGIN of the budget: those buffers do not
        // shrink to make room for the rows, and a load that lent beside them at 131,072
        // positions with the head took MARGIN for it (15.42 GB used of a budget of 15.42).
        // Otherwise the load is as without the switch, and says so (`lending`).
        let z = Dims { d, vocab, layers, attention: (0..layers).filter(|l| g.tensors.contains_key(&format!("blk.{l}.attn_q.weight"))).count(), experts, used, ff, heads, kv, dim, keys, values, dk, low, streams, blocks };
        // What of a file's tensors the load puts in VRAM, as stored (f16 as f32: `load`): all
        // of a type it reads but those `skip` names.
        let stored = |g: &gguf::Gguf, skip: &dyn Fn(&str) -> bool| -> u64 {
            let read = [gguf::F32, gguf::Q8_0, gguf::Q4_0, gguf::IQ4_NL, gguf::F16, gguf::BF16, gguf::Q4_K, gguf::Q5_K, gguf::Q6_K, gguf::IQ4_XS];
            g.tensors.iter().filter(|(name, t)| read.contains(&t.typ) && !skip(name.as_str())).map(|(name, t)| t.bytes() as u64 * if t.typ == gguf::F16 || (t.typ == gguf::BF16 && name.ends_with(".ple_conv1d.weight")) { 2 } else { 1 }).sum()
        };
        let beyond = |name: &str| name.strip_prefix("blk.").and_then(|rest| rest.split('.').next()?.parse::<usize>().ok()).is_some_and(|l| l >= layers); // a drafting layer the file holds: not loaded
        let experts_or_cpu = |name: &str| name.ends_with("_exps.weight") || name == "token_embd.weight" || name == "per_layer_token_embd.weight" || beyond(name); // the store's, and the CPU's two tables
        let cpu = |name: &str| name == "token_embd.weight"; // the head's experts are all in VRAM, its table in RAM
        let asked = std::env::var("KEYHOLE_LEND").ok().and_then(|n| n.parse::<usize>().ok()).filter(|_| batch_max >= LEND_FROM).map_or(0, |n| n.min(ctx));
        let model_path = path;
        let head_file = head.map(|(path, _, _)| if path == model_path { crate::sources::read_model(path) } else { gguf::read(path) }.and_then(|g| g.readable().map(|_| g))).transpose()?; // read once: here, and to load the head; the model's own file where it holds its head (mtp.rs)
        let head_typ = match (head, &head_file) {
            (Some((path, _, _)), Some(hg)) => super::mtp::fits(&g, hg).map_err(|why| io::Error::new(io::ErrorKind::InvalidData, format!("{} does not fit this model as its drafting head: {why}", path.display())))?,
            _ => gguf::Q4_0,
        };
        let (weights, head_weights) = if asked > LEND_FROM { (stored(&g, &experts_or_cpu), head_file.as_ref().map(|hg| stored(hg, &cpu))) } else { (0, None) };
        let head_stored = head_file.as_ref().map(|hg| stored(hg, &cpu)); // for KEYHOLE_VRAM_WATCH's ledger
        let (vram, keys_least) = (gpu.vram(), (2 * z.attention * kv_floats * 4) as u64);
        let reckon = |lend_to: usize| beside(&z, weights, head_weights, (copies, held), ctx, if lend_to > LEND_FROM { lend_to } else { batch_max.clamp(1, ctx) }, lend_to > LEND_FROM, kv16, store.expert_bytes());
        // The budget read now is larger than the one a load that holds all this has: so it is
        // read holding as much (`Gpu::vram_holding`), and what that took is said (`lending`).
        // The load keeps the same spare beside the rows as beside the experts (`spare`). NVIDIA's driver takes some 0.3 GB
        // more in a session's first seconds of work (0.27 to 0.30 GB after three loads on an RTX 3090), which `made_ahead`
        // does not bring forward there: room for it is kept beside the spare. RADV on Linux grows as much in a reply's first
        // passes: the command memory of each new length of checking run, 0.12 GB with runs made ahead up to 3 positions
        // and 0.28 GB up to 8 (KEYHOLE_VRAM_WATCH, the RX 9070 XT). Where that growth found the card full, amdgpu evicted
        // the engine's own buffers inside the submission that asked for it, while the GPU waited for the CPU, and reset
        // the GPU after 10 s (results/cards.md): 0.4 GB is kept for it beside the spare (KEYHOLE_GROWTH_GB).
        let growth = std::env::var("KEYHOLE_GROWTH_GB").ok().and_then(|v| v.parse::<f64>().ok()).filter(|gb| gb.is_finite() && *gb >= 0.0).map(|gb| gb * 1e9);
        let margin = spare() + growth.unwrap_or(if gpu.vendor == 0x10DE { 3e8 } else if cfg!(target_os = "linux") { 4e8 } else { 0.0 });
        let probe = (asked > LEND_FROM).then(|| {
            let (need, t0) = (reckon(asked) + keys_least, Instant::now());
            (gpu.vram_holding(need, margin as u64, 1 << 30), t0.elapsed().as_secs_f64())
        });
        let fits = probe.is_some_and(|(holding, _)| holding.is_ok_and(|(budget, used)| used as f64 + margin <= budget as f64));
        let lend_to = if fits { asked } else { 0 };
        let max = if lend_to > LEND_FROM { lend_to } else { batch_max.clamp(1, ctx) };
        // A long piece's first two kernels of a mixer, the write-back with the norm and the down product, in turns of TURN
        // positions (crate::mma::held): a piece of 2,048 writes 67 MB of normed streams and reads them again, more than the
        // card's last cache holds, and 1,024 positions' stay in it from the one kernel to the other. By turn the three
        // write-backs (the first layer's, a layer's after the MoE, after the token mixer) and the product.
        // KEYHOLE_MIXER_TURNS=0: all of a piece's positions at once, as before.
        use crate::mma::held::TURN;
        let turns_past = crate::mma::held::turns_past(dd * 4);
        let turning = matrix_units && !two && max > turns_past && std::env::var("KEYHOLE_MIXER_TURNS").map_or(true, |v| v != "0");
        let turning = crate::mma::held_in(&set.placed, crate::mma::Codes::Q8, low + inject, dd).filter(|_| turning);
        let mixer_turns: Vec<([usize; 3], usize, [u32; 3])> = turning.map_or(vec![], |form| {
            (0..max.div_ceil(TURN))
                .map(|i| {
                    let from = i * TURN;
                    let constants = |first: Option<f64>| [vec![("D", f(d)), ("EPS", eps)], first.map_or(vec![], |first| vec![("FIRST", first), ("GATE", f(experts))]), vec![("FROM", f(from))]].concat();
                    let backs = [(moe_back(four[0]), Some(1.0)), (moe_back(four[0]), Some(0.0)), (mixer_back(four[0]), None)].map(|(kernel, first)| make(small, (k::back_from(&kernel), constants(first))));
                    let (kernel, grid) = crate::mma::held::kernel(form, low + inject, dd, low + inject, 0, Some((from, TURN)));
                    (backs, make(q8_, kernel), grid)
                })
                .collect()
        });
        let reckoned = vram.map_or(0, |(_, used)| used) + reckon(lend_to); // against what the card holds when the shared buffers are sized, with KEYHOLE_TIMES
        // The indexer's raw keys are read once, when their block of four is pooled: a layer keeps
        // them in a ring (k::raw_ring), 512 bytes a position of the context less in each of
        // twelve layers; the head's layer too (`head_ring`).
        let (raw_ring, head_ring) = (k::raw_ring(ctx, max), if super::keep::head_ring() { k::raw_ring(ctx, max) } else { ctx.next_multiple_of(4) });
        let [idx_prep, idx_pool] = [k::idx_prep(), k::idx_pool()].map(|source| make("indexer", (source, vec![("EPS", eps), ("RAW_RING", f(raw_ring))])));
        let [head_idx_prep, head_idx_pool] = [k::idx_prep(), k::idx_pool()].map(|source| make("indexer", (source, vec![("EPS", eps), ("RAW_RING", f(head_ring))])));
        let score_row = k::score_row(ctx); // blocks a position's row of the indexer's scores holds
        let idx_scores = make("indexer", (k::idx_scores(), vec![("BUDGET", f(blocks)), ("ROW", f(score_row))]));
        let idx_select = make("indexer", (k::idx_select_rows(score_row), vec![("BUDGET", f(blocks)), ("ROW", f(score_row))])); // its array sized in the source for the context's rows
        // A batch's piece's scores (k::idx_scores_long): IDX_SCORES's words for a fraction of its
        // reads and workgroups. KEYHOLE_LONG_SCORES=0: IDX_SCORES for every run, as before.
        let idx_scores_long = (std::env::var("KEYHOLE_LONG_SCORES").as_deref() != Ok("0")).then(|| make("indexer", (k::idx_scores_long(), vec![("BUDGET", f(blocks)), ("ROW", f(score_row))])));
        // A long piece's on the units with the queries and keys as 16-bit floats (KEYHOLE_READ16, mma::index16; KEYHOLE_READ16_INDEX=0: not), and the kernel that makes the queries so.
        let scores16 = (read16 && idx_scores_long.is_some() && std::env::var("KEYHOLE_READ16_INDEX").map_or(true, |v| v != "0")).then(|| {
            let (marker, per) = crate::mma::index16::marker(score_row, blocks);
            (make("indexer", (crate::mma::index16::QUERIES.to_string(), vec![])), make("indexer", (marker, vec![])), per)
        });
        // A short run's scores in the same form and a step's, so many positions a workgroup (k::idx_scores_short): one on
        // AMD's cards, where it was measured; elsewhere IDX_SCORES's, as before. KEYHOLE_SHORT_SCORES=N, 0 for none.
        let short_scores: usize = std::env::var("KEYHOLE_SHORT_SCORES").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::from(gpu.vendor == 0x1002));
        let idx_scores_short = (short_scores > 0 && idx_scores_long.is_some()).then(|| make("indexer", (k::idx_scores_short(short_scores), vec![("BUDGET", f(blocks)), ("ROW", f(score_row))])));
        let attn_out = q8(&mut make, d, heads * dim);
        // The fixed weights a file holds in other packings than Q8_0 there (ISTA-DASLab's BF16 attn_k, attn_v and
        // ssm_beta_alpha, and their K-quants by layer; unsloth's UD-IQ2_XXS's Q6_K attention): a layer's projection whose
        // parts are in two packings is a product of each part into its one row (k::into), as with KEYHOLE_IQ4's copies,
        // a Q8_0 part in the shapes chosen for the whole projection; an output product is one of its own packing. The
        // products of each such place by packing (`ByPacking`); a layer picks its tensor's (`fixed`, below). A layer
        // whose tensors are all Q8_0 keeps its products, and its bits.
        let packing_of = |l: usize, part: &str| g.tensors.get(&format!("blk.{l}.{part}")).map(|t| t.typ);
        let kq_kinds = |part: &str| {
            let mut found: Vec<crate::kquants::Kq> = vec![];
            for kind in (0..layers).filter_map(|l| kq_of(&format!("blk.{l}.{part}"))) {
                if !found.contains(&kind) {
                    found.push(kind);
                }
            }
            found
        };
        let attention: Vec<usize> = (0..layers).filter(|&l| packing_of(l, "attn_q.weight").is_some()).collect();
        let linear: Vec<usize> = (0..layers).filter(|&l| packing_of(l, "attn_qkv_gate.weight").is_some()).collect();
        let (q_rows, kv_rows) = (2 * heads * dim, 2 * kv * dim);
        // A Q8_0 part of a projection is needed where a layer's other part is in another packing.
        let split_attn = |l: usize| packing_of(l, "attn_q.weight") != packing_of(l, "attn_k.weight");
        let q8_part = |layers: &[usize], split: &dyn Fn(usize) -> bool, part: &str| layers.iter().any(|&l| split(l) && packing_of(l, part) == Some(gguf::Q8_0));
        let in_bf16 = |layers: &[usize], part: &str| layers.iter().any(|&l| packing_of(l, part) == Some(gguf::BF16));
        let attn_q_by = ByPacking {
            q8: q8_part(&attention, &split_attn, "attn_q.weight").then(|| q8_in(&mut make, q_rows, d, qkv_row, 0)),
            bf16: None,
            k: kq_kinds("attn_q.weight").into_iter().map(|kind| (kind, both(two, |i| super::quants::kproduct(&mut make, sets[i], kind, q_rows, d, qkv_row, 0, matrix_units, None)))).collect(),
        };
        let attn_kv_by = ByPacking {
            q8: q8_part(&attention, &split_attn, "attn_k.weight").then(|| q8_in(&mut make, kv_rows, d, qkv_row, q_rows)),
            bf16: in_bf16(&attention, "attn_k.weight").then(|| bf16_in(&mut make, "BF16 products", kv_rows, d, qkv_row, q_rows)),
            k: kq_kinds("attn_k.weight").into_iter().map(|kind| (kind, both(two, |i| super::quants::kproduct(&mut make, sets[i], kind, kv_rows, d, qkv_row, q_rows, matrix_units, None)))).collect(),
        };
        let attn_out_by = ByPacking {
            q8: Some(attn_out),
            bf16: None,
            k: kq_kinds("attn_output.weight").into_iter().map(|kind| (kind, both(two, |i| super::quants::kproduct(&mut make, sets[i], kind, d, heads * dim, d, 0, matrix_units, None)))).collect(),
        };
        // attn_qkv_gate's K-quants (unsloth's files) and ssm_beta_alpha's Q8_0 beside them, as before (`qkvz_k`, `ba8`).
        let split_linear = |l: usize| packing_of(l, "attn_qkv_gate.weight") != packing_of(l, "ssm_beta_alpha.weight");
        let linear_qkvz_by = ByPacking { q8: q8_part(&linear, &split_linear, "attn_qkv_gate.weight").then(|| q8_in(&mut make, qkvz, d, row, 0)), bf16: None, k: qkvz_k };
        let linear_ba_by = ByPacking { q8: ba8, bf16: in_bf16(&linear, "ssm_beta_alpha.weight").then(|| bf16_in(&mut make, "BF16 products", row - qkvz, d, row, qkvz)), k: vec![] };
        // A projection in two packings as one kernel for a step and a short run (qwen4.rs `joined_runs`), by its parts'
        // packings: as kernels of their own the two are two dispatches with a barrier between them. Each part's rows keep
        // their kernel's code, so their bits. KEYHOLE_JOINED=0: a kernel each, as before. Not with KEYHOLE_IQ4's copies.
        let joined_on = lean.is_none() && std::env::var_os("KEYHOLE_JOINED").is_none_or(|v| v != "0");
        let short_of = |by: &ByPacking, t: u32, i: usize| -> Vec<(usize, usize, [u32; 3])> {
            match crate::kquants::Kq::dense(t) {
                Some(kind) => by.k.iter().find(|p| p.0 == kind).expect("a product for every K-quant of the tensor").1[i].short_runs(),
                None if t == gguf::BF16 => by.bf16.expect("a product of the tensor in BF16")[i].short_runs().to_vec(),
                None => by.q8.expect("a product of the tensor in Q8_0")[i].short_runs().to_vec(),
            }
        };
        let mut joined_of = |among: &[usize], parts: [&str; 2], bys: [&ByPacking; 2]| -> Vec<([u32; 2], Two<Option<Vec<(usize, usize, [u32; 3])>>>)> {
            let mut found: Vec<([u32; 2], Two<Option<Vec<(usize, usize, [u32; 3])>>>)> = vec![];
            for &l in among {
                let ts = parts.map(|part| packing_of(l, part).expect("a layer's projection has both its parts"));
                if joined_on && ts != [gguf::Q8_0; 2] && !found.iter().any(|f| f.0 == ts) {
                    found.push((ts, both(two, |i| joined_runs(&mut make, &texts, &short_of(bys[0], ts[0], i), &short_of(bys[1], ts[1], i)))));
                }
            }
            found
        };
        let attn_joined = joined_of(&attention, ["attn_q.weight", "attn_k.weight"], [&attn_q_by, &attn_kv_by]);
        let linear_joined = joined_of(&linear, ["attn_qkv_gate.weight", "ssm_beta_alpha.weight"], [&linear_qkvz_by, &linear_ba_by]);
        if !attn_joined.is_empty() || !linear_joined.is_empty() {
            let lengths = |runs: &Two<Option<Vec<(usize, usize, [u32; 3])>>>| runs[0].as_ref().map_or(0, |r| r.iter().filter(|r| r.2[1] > 0).count());
            // A projection's layers may hold their parts in several pairs of packings: a count for each pair.
            let said: Vec<String> = [("the attention's", &attn_joined), ("the linear attention's", &linear_joined)]
                .iter()
                .filter(|(_, joined)| !joined.is_empty())
                .map(|(name, joined)| format!("{name} for {} of 6 lengths of run", joined.iter().map(|(_, runs)| lengths(runs).to_string()).collect::<Vec<_>>().join(", ")))
                .collect();
            println!("  a projection in two packings as one kernel for a step and a short run (KEYHOLE_JOINED=0: a kernel each): {}", said.join("; "));
        }
        if gpu.reels {
            println!("  a written run's commands go to the driver past wgpu's recording (KEYHOLE_RAW_RUNS=0: through it)");
        }
        let linear_out_by = ByPacking {
            q8: Some(linear_out),
            bf16: None,
            k: kq_kinds("ssm_out.weight").into_iter().map(|kind| (kind, both(two, |i| super::quants::kproduct(&mut make, sets[i], kind, d, values * dk, d, 0, matrix_units, None)))).collect(),
        };
        // The router, with the shared expert's gate as its last row: f32 in the file, read as bf16 where every weight is one (`load_halved`).
        let route = [[product(&mut make, "router", k::f32s, experts + 1, d, 1); 2], bf16(&mut make, "router", experts + 1, d)];
        // The indexer's projections of a long piece on the units, as the router's below.
        let idx16 = read16.then(|| {
            let (marker, grid) = crate::mma::rounded::bf16_marker(5 * 128, d, false);
            (make("indexer", (marker, vec![])), grid)
        });
        // A long piece's router on the units with h′ as 16-bit floats too (mma::rounded::bf16), a third of its time, in the layers that are read so: behind the first ones, which stay
        // exact, it moves nothing that can be measured. KEYHOLE_READ16_ROUTER=0: in 32 bits.
        let read16_has = |name: &str| read16 && std::env::var(name).map_or(true, |v| v != "0");
        let route16 = (read16_has("KEYHOLE_READ16_ROUTER") && mixers16[1].is_some()).then(|| {
            [true, false].map(|wide| {
                let (marker, grid) = crate::mma::rounded::bf16_marker(experts + 1, d, wide);
                (make("router", (marker, vec![])), grid)
            })
        });
        let send = (super::batch::long_x_asked() && super::batch::send_groups(false) > 0).then(|| make(small, (k::send(), vec![("D4", f(d / 4))])));
        let pick = make("router's picks", (k::pick(experts, used), vec![("EXPERTS", f(experts)), ("USED", f(used)), ("SIZE", f(k::pick_size(experts)))]));
        let pick_host = encode::hand().then(|| make("router's picks", (k::pick_host(experts, used, d), vec![("EXPERTS", f(experts)), ("USED", f(used)), ("SIZE", f(k::pick_size(experts))), ("D", f(d))])));
        let expert_constants = || vec![("COLS", f(d)), ("FF", f(ff))];
        // The routed experts' kernels, for the packing of the file's experts (store.rs): IQ4_NL, or
        // the 8-bit file's Q8_0, whose rows are twice the words; or each layer's packings of K-quants
        // and IQ4_XS (unsloth's files, docs/quants.md; quants.rs).
        let format = store.format;
        assert!(!store.kinds.is_empty() || matches!(format, Format::Iq4nl | Format::Q8), "a qwen4exp's experts are IQ4_NL, Q8_0 or K-quants, not {format:?}");
        // A slot of VRAM for each layer's experts: of a file whose layers' experts differ in size, each layer's own (`slot_sizes`).
        let expert_sizes: Vec<usize> = (0..layers).map(|l| store.kinds.get(l).map_or(store.expert_bytes(), |&kinds| crate::kquant_kernels::Layout::new(d, ff, kinds).bytes())).collect();
        let ones = slot_sizes(&expert_sizes, store.expert_bytes(), 2 * z.attention, asked > LEND_FROM);
        let few_threads = set.kq.fewer;
        // Each packing's shape of kernel (`kquant_wide::shape`), gate and up's and down's, where it is not as built.
        let mut wide: Vec<(crate::kquants::Kq, bool, crate::kquant_wide::Wide)> = vec![];
        for (kq, down) in store.kinds.iter().flat_map(|k| [(k[0], false), (k[2], true)]) {
            if let Some(w) = set.kq.of(kq, down).filter(|_| !wide.iter().any(|known| (known.0, known.1) == (kq, down))) {
                wide.push((kq, down, w));
            }
        }
        if !wide.is_empty() {
            assert!(!wide.iter().any(|(_, _, w)| w.passes()) || gpu.device.features().contains(wgpu::Features::SUBGROUP), "KEYHOLE_KQ_SHAPE: /pass and /kept need the card's subgroup operations (KEYHOLE_SUBGROUPS=1)");
            let said: Vec<String> = wide.iter().map(|(kq, down, w)| format!("{} in {} {w}", if *down { "down" } else { "gate and up" }, kq.name())).collect();
            println!("  the VRAM experts' kernels of this card's own shape (KEYHOLE_KQ_SHAPE=0: as built): {}", said.join(", "));
        } else if few_threads && !store.kinds.is_empty() {
            println!("  the VRAM experts' kernels with fewer threads a row (KEYHOLE_KQ_SHAPE=1)");
        }
        let kq_experts = (!store.kinds.is_empty()).then(|| super::quants::kexperts(&mut make, &store, &ones, sets[0]));
        let kq_alt = (two && kq_experts.is_some()).then(|| super::quants::kexperts(&mut make, &store, &ones, sets[1]));
        let kq_run_alt = kq_alt.as_ref().map(|kx| kx.run.clone());
        let run_kernels = super::run_experts::Kernels::new(&gpu, &mut make, &store, &ones, sets[0]); // a written run's experts by expert
        let q8_experts = format == Format::Q8;
        let words = |cols: usize| cols / 32 * format.body() / 4; // of a row of `cols` weights
        // The VRAM experts' kernels over IQ4_NL (and the head's over Q4_0) take their levels from a
        // table in workgroup memory (k::levels_shared): the same bits. On Qwen4-35B-A3B's 4-bit
        // experts the shared and VRAM experts of a pass took 1.87 ms for 2.03 (one position) to
        // 3.77 for 4.28 (four) on the GPU's clock, and the passes as long as before: there the GPU
        // waits for the CPU's sums after its experts in most layers. KEYHOLE_LEVELS=0: from a
        // constant array, as before.
        let levels = std::env::var_os("KEYHOLE_LEVELS").is_none_or(|v| v != "0");
        let (iq4_in, iq4_out) = match levels {
            true => (k::experts_in(), k::experts_out()),
            false => (k::experts_in_plain(), k::experts_out_plain()),
        };
        // A short run's positions next to each other in the VRAM experts' grid (k::positions_together).
        let gate_up = if q8_experts { k::experts_in_q8() } else { iq4_in.clone() };
        let experts_in = make("VRAM experts", (if k::positions_together() { k::together(gate_up) } else { gate_up }, expert_constants()));
        let experts_out = make("VRAM experts", (if q8_experts { k::experts_out_q8() } else { iq4_out.clone() }, expert_constants()));
        let shared_in = q8(&mut make, 2 * ff, d);
        let swiglu = make(small, (k::swiglu(), vec![("N", f(ff))]));
        let swiglu_beside = make(small, (k::swiglu_beside(), vec![("N", f(ff))]));
        let shared_out = q8(&mut make, d, ff);
        let shared_glu = both(two, |i| glu(&mut make, sets[i], q8_, true, d, ff)); // the activation and that product in one (step_shapes.rs)
        // The shared expert in a K-quant (unsloth's UD-Q2_K_XL: Q5_K): gate with up, and down, each a product of its packing.
        let shared_in_by = ByPacking {
            q8: Some(shared_in),
            bf16: None,
            k: kq_kinds("ffn_gate_shexp.weight").into_iter().map(|kind| (kind, both(two, |i| super::quants::kproduct(&mut make, sets[i], kind, 2 * ff, d, 2 * ff, 0, matrix_units, None)))).collect(),
        };
        let shared_out_by = ByPacking {
            q8: Some(shared_out),
            bf16: None,
            k: kq_kinds("ffn_down_shexp.weight").into_iter().map(|kind| (kind, both(two, |i| super::quants::kproduct(&mut make, sets[i], kind, d, ff, d, 0, matrix_units, None)))).collect(),
        };
        let ple_kv = by_type(&mut make, ple_t, dd + d, d);
        let ple_c = make(small, (k::ple_c(), vec![("D", f(d)), ("EPS", eps), ("ROOT", (d as f64).sqrt() as f32 as f64)]));
        let ple_x = make(small, (k::ple_x(), vec![("D", f(d)), ("EPS", eps)]));
        let ple_hist = make(small, (k::ple_hist(), vec![("D", f(d))]));
        let logits = q8(&mut make, vocab, d);
        // The logits a pick needs, into RAM as few (few.rs): what finds them and sends them.
        let few_kernels = few::asked().then(|| {
            let rows = || vec![("ROWS", f(vocab))];
            [make(small, (k::few_prep(), vec![])), make(small, (k::few_max(), rows())), make(small, (k::few_hist(), rows())), make(small, (k::few_threshold(), vec![])), make(small, (k::few_pick(), rows())), make(small, (k::few_out(SHORT), rows()))]
        });
        let many = |part: usize, rows: usize, cols: usize| (if q8_experts { k::experts_many_q8() } else { k::experts_many() }, vec![("ROWS", f(rows)), ("BLOCKS", f(cols / 32)), ("PERIOD", f(k::period(words(cols)))), ("PART", f(part)), ("MATRIX", f(store.matrix_bytes() / 4))]);
        let by_expert = "experts by expert";
        let grouped_kernels = [
            make(by_expert, many(0, ff, d)),
            make(by_expert, many(1, ff, d)),
            make(by_expert, many(2, d, ff)),
            make(by_expert, (k::many_act(), vec![("FF", f(ff))])),
            make(by_expert, (k::many_sum(), vec![("D", f(d)), ("USED", f(used))])),
        ];
        // A short piece's gate, up and activation by expert where the experts are IQ4_NL or Q8_0 (batch.rs `by_expert`).
        let in_by_expert = make(by_expert, (k::experts_in_by_expert(q8_experts), expert_constants()));
        // With the card's matrix units, a long piece's experts by expert on them too (crate::mma), each
        // on the bindings of the layer's kernel it stands in for; but on AMD's units not UD-IQ4_XS's, whose
        // row kernel (kquant_rows) reads as fast there (`mma::over_rows`), nor experts wider than
        // Qwen4-35B-A3B's 512: Flash-Next's, 640 wide, took 1.50 and 1.91 us a pair on the units for the
        // batch kernel's 1.12 and 1.15 in pieces of 2,048, and 3.13 for 1.54 in pieces of 677 (not understood).
        let row_kernel = kq_experts.is_some() && super::quants::by_rows(&store);
        // Nor where kquant_many's kernels take the experts and long pieces go in f32 (`mma::Way::floats`): on an RX 7900 GRE a
        // read of 16,384 tokens then went at 1,721.90 and 1,710.98 tok/s for 1,532.86 and 1,521.11 on UD-Q5_K_M, at 1,841.93
        // for 1,616.79 on UD-Q4_K_M and at 1,799.08 for 1,552.68 on UD-Q6_K_XL. KEYHOLE_MMA=all: on the units.
        let kq_floats = set.many.shapes().is_some() && crate::mma::way().floats && kq_experts.is_some() && !crate::mma::over_rows();
        // The matrix units take a long piece's experts by expert where they have codes for every layer's packings.
        let coded = store.kinds.iter().flatten().all(|&kq| crate::mma::Codes::has(kq));
        let many_units: Option<Vec<[usize; 3]>> = (matrix_units && crate::mma::experts() && (!row_kernel || crate::mma::over_rows()) && ff <= 512 && coded && !kq_floats).then(|| {
            let mut made: Vec<(String, usize)> = vec![];
            let mut unit = |source: String| match made.iter().find(|m| m.0 == source) {
                Some(m) => m.1,
                None => {
                    let kernel = make(by_expert, (source.clone(), vec![]));
                    made.push((source, kernel));
                    kernel
                }
            };
            (0..layers)
                .map(|l| match &kq_experts {
                    None => {
                        let codes = if q8_experts { crate::mma::Codes::Q8 } else { crate::mma::Codes::Iq4 };
                        let matrix = store.matrix_bytes() / 4;
                        [0, 1, 2].map(|part| {
                            let (rows, cols) = if part < 2 { (ff, d) } else { (d, ff) };
                            unit(crate::mma::marker_many(codes, part * matrix, rows, cols, grouped_kernels[part]))
                        })
                    }
                    Some(kx) => {
                        let kinds = store.kinds[l];
                        let gate = crate::kquant_kernels::Layout::new(d, ff, kinds).gate;
                        [(0, 0, ff, d), (1, gate, ff, d), (2, 2 * gate, d, ff)]
                            .map(|(part, at, rows, cols)| unit(crate::mma::marker_many(crate::mma::Codes::of(kinds[part]), at, rows, cols, kx.many[l][part])))
                    }
                })
                .collect()
        });
        // The head's, if it is loaded: its file is Q4_0 throughout (Flash-Next's) or Q8_0 (Qwen4-35B-A3B's), but for
        // its norms and its indexer, its shapes the model's. The products of eh_proj's halves, the mixers' down, up and
        // the output mixer's down, the attention's two, the shared expert's two, the output matrix; then its normed
        // inputs and its experts' two kernels.
        let head_q8 = head_typ == gguf::Q8_0;
        // With KEYHOLE_HEAD_LIST=K, the head's logits are those of a list of tokens only (`head_list`).
        let head_list = match head.and(std::env::var("KEYHOLE_HEAD_LIST").ok()) {
            Some(k) => head_list(&k, vocab, &g.token_types)?,
            None => None,
        };
        // With KEYHOLE_HEAD_SEEN=N beside a list, room in it for N tokens more: those the context comes to hold
        // (`draft::Seen`). The head's output matrix and the ten are made for the list at its longest.
        let head_seen = match (&head_list, std::env::var("KEYHOLE_HEAD_SEEN")) {
            (Some(_), Ok(n)) => n.parse::<usize>().map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, format!("KEYHOLE_HEAD_SEEN is {n:?}: it takes a number of tokens, such as 8192, or 0 for none")))?,
            _ => 0,
        };
        let head_rows = head_list.as_ref().map_or(vocab, |list| list.len() + head_seen);
        // The head's output matrix as stored and the list's rows of it, in its order, then rows of zeros for the tokens it may
        // come to hold (`head_seen`): read here, so that the rows' first looks are made beside what the load does next.
        let mut looks = None; // where a draft step takes one (`draft::looking`)
        let limits = gpu.device.limits();
        let group = limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) as usize; // its kernel's threads at most
        let mut listed = match (head, &head_file, &head_list) {
            (Some((path, _, _)), Some(hg), Some(list)) => {
                let (all, row) = (hg.bytes(&mut File::open(path)?, "output.weight", head_typ)?, d / 32 * if head_q8 { 34 } else { 18 });
                let mut rows: Vec<u8> = list.iter().flat_map(|&t| &all[t as usize * row..][..row]).copied().collect();
                rows.resize(head_rows * row, 0);
                looks = draft::looking(d, head_rows, group).then(|| draft::Looks::begin(&gpu, d, head_q8, list, head_rows, &rows));
                Some((all, rows))
            }
            _ => None,
        };
        let head_kernels = head.map(|_| {
            let shapes = [(d, d), (low + inject, dd), (dd, low), (low, dd), (qkv_row, d), (d, heads * dim), (2 * ff, d), (d, ff), (head_rows, d)];
            let products = shapes.map(|(rows, cols)| match head_q8 {
                true => both(two, |i| {
                    let shapes = product_shapes(&mut make, sets[i], q8_, "q8", rows, cols, rows, 0);
                    product_in(&mut make, q8_, k::q8, rows, cols, k::period(cols / 4), shapes)
                }),
                false => both(two, |i| {
                    let (shapes, period) = (product_shapes(&mut make, sets[i], "Q4_0 products", "q4", rows, cols, rows, 0), k::period(cols / 8));
                    let product = product_in(&mut make, "Q4_0 products", k::q4, rows, cols, period, shapes);
                    // The catch-up's products of a long piece (`draft::catch_up`: `eh`, `up` and `attn_in`) a thread a row, the same bits.
                    let caught_up = [(d, d), (dd, low), (qkv_row, d)].contains(&(rows, cols)) && rows % period == 0;
                    let long = k::LongQ4::of(cols).filter(|_| caught_up && k::long_q4_wanted(gpu.vendor, gpu.device_id));
                    let constants = || vec![("ROWS", f(rows)), ("BLOCKS", f(cols / 32)), ("PERIOD", f(period))];
                    Product { mma: long.map(|s| (make("Q4_0 products", (k::long_q4(cols, s), constants())), s.grid(rows, period))), ..product }
                }),
            });
            let input = make(small, (k::head_in(d), vec![("D", f(d)), ("EPS", eps)]));
            // A draft step's ten most likely, found on the GPU as the CPU finds them (k::TOP10).
            let top10 = [1.0, 0.0].map(|first| make("the ten largest logits", (if head_seen > 0 { k::top10_live().0 } else { k::top10().0 }, vec![("N", f(head_rows)), ("FIRST", first)])));
            // In place of the output product and the ten's first round, where the head drafts over a list: h along a first
            // look's directions, and the look (crate::look).
            let look = looks.is_some().then(|| {
                let along = make("BF16 products", (k::bf16_as("1x1a8".parse().expect("a shape")), vec![("ROWS", f(k::LOOK_DIRS + 1)), ("BLOCKS", f(d / 32)), ("PERIOD", 1.0)]));
                (along, make("the ten largest logits", (k::look(head_q8, d, head_rows, group), vec![])))
            });
            // The model's most likely tokens after a pass's run, for the next pass's first draft step on a
            // guess (k::BEST), and the residual it starts from (k::COPY_ROW).
            let best = ([1.0, 0.0].map(|first| make("the most likely token", (k::best().0, vec![("N", f(vocab)), ("FIRST", first)]))), make(small, (k::copy_row(), vec![("N", f(dd))])));
            // What lies between two draft steps of a chain on the GPU (k::HEAD_NEXT, `draft::Chain`).
            let next = make(small, (k::head_next(), vec![("D", f(d)), ("Q8", if head_q8 { 1.0 } else { 0.0 }), ("MARGIN", draft::MARGIN)]));
            let (experts_in, experts_out) = match head_q8 {
                true => (k::experts_in_q8(), k::experts_out_q8()),
                false => (k::q4_0(iq4_in.clone()), k::q4_0(iq4_out.clone())),
            };
            // Its mixers' low-rank step, up product and output in one (k::mixer_up): with the inject rows, and its output mixer's without.
            let fused = [inject, 0].map(|inject| mixer_up(&mut make, if head_q8 { q8_ } else { "Q4_0 products" }, if head_q8 { "q8" } else { "q4" }, d, low, inject));
            let glu = both(two, |i| glu(&mut make, sets[i], if head_q8 { q8_ } else { "Q4_0 products" }, head_q8, d, ff));
            (products, [input, make("VRAM experts", (experts_in, expert_constants())), make("VRAM experts", (experts_out, expert_constants()))], (top10, look), fused, best, next, glu)
        });
        // A long piece's experts by expert where they take kernels of their own: the matrix units', or those of `KExperts::long`
        // (quants.rs), each on the bindings of the one it stands in for; for each set of shapes, the units' for both.
        let own_long = |kx: &super::quants::KExperts, pipes: &mut Vec<wgpu::ComputePipeline>, kinds: &mut Vec<&'static str>, labels: &mut Vec<String>| -> Option<batch::LongParts> {
            let long = kx.long.as_ref()?;
            let mut made: Vec<(usize, usize)> = vec![]; // a kernel, and the long piece's in its place
            let mut own = |like: usize, own: &Option<(String, Vec<(&'static str, f64)>)>| {
                let Some((source, constants)) = own else { return like };
                made.iter().find(|m| m.0 == like).map(|m| m.1).unwrap_or_else(|| {
                    let kernel = gpu.kernel_like(source, constants, Gpu::clears() && !crate::kquant_reads::uncleared(source), Some(&pipes[like]));
                    (pipes.push(kernel), kinds.push(by_expert), labels.push(format!("{constants:?}")));
                    made.push((like, pipes.len() - 1));
                    pipes.len() - 1
                })
            };
            let parts = (long.parts.iter().zip(&kx.many)).map(|(long, many)| [0, 1, 2].map(|part| own(many[part], &long[part]))).collect();
            Some(batch::LongParts { from: long.from, parts, column: long.column, tiles: long.tiles })
        };
        let units_take_experts = many_units.is_some();
        use crate::kquants::Kq;
        // A long piece's experts by expert in 16 bits (KEYHOLE_READ16, mma::rounded): [layer] gate's, up's and down's kernels, and by whether the codes are
        // looked up in tables (IQ4_XS) the kernels that make the inputs of gate and up, and the activations with down's.
        // The experts all in IQ4_NL or all in Q8_0, each matrix's codes and behind them its scales, or in K-quants: the layers whose packings have a kernel
        // (`rounded::expert`) and whose gate and up have one; the others of a file keep theirs.
        let plain = kq_experts.is_none().then_some(if q8_experts { crate::mma::Codes::Q8 } else { crate::mma::Codes::Iq4 });
        let looked = |l: usize, part: usize| plain.map_or_else(|| store.kinds[l][part] == Kq::Iq4xs, |codes| codes == crate::mma::Codes::Iq4);
        let in16 = |l: usize| -> Option<[crate::mma::rounded::Packing; 3]> {
            let Some(codes) = plain else {
                let [Some(gate), Some(up), Some(down)] = store.kinds[l].map(crate::mma::rounded::expert) else { return None };
                return (gate == up).then_some([gate, up, down]);
            };
            Some([codes.into(); 3])
        };
        let rounded_parts = (crate::mma::rounded::experts() && (crate::mma::rounded::first_layer()..layers).any(|l| in16(l).is_some())).then(|| {
            use crate::mma::{rounded, Rows};
            let [gate_form, down_form] = rounded::many();
            let mut made: Vec<((rounded::Packing, usize, bool), usize)> = vec![];
            let mut add = |pipes: &mut Vec<wgpu::ComputePipeline>, pipe: wgpu::ComputePipeline, label: String| {
                (pipes.push(pipe), kinds.push(by_expert), labels.push(label));
                pipes.len() - 1
            };
            // [layer]: gate and up with the activation in one, and down, both into 16-bit floats.
            let parts: Vec<Option<[usize; 2]>> = (0..layers)
                .map(|l| {
                    let of = in16(l)?;
                    // A matrix of gate's size in vec4 of 16 bytes, and where an expert's parts begin as the pairs' lists count (`Grouped::unit`): in vec4, or in words where they are `plain`.
                    let gate = if plain.is_some() { store.matrix_bytes() / 16 } else { crate::kquant_kernels::Layout::new(d, ff, store.kinds[l]).gate };
                    let (vec4, each) = (plain.is_none(), if plain.is_some() { 4 } else { 1 });
                    let looked = looked(l, 2);
                    Some([(0, 0, ff, d, gate_form, rounded::Out::Activation { up: gate as u32, tables: looked }), (2, 2 * gate * each, d, ff, down_form, rounded::Out::Halves)].map(|(part, at, rows, cols, form, out)| {
                        let key = (of[part], at, looked && part == 0);
                        if let Some(m) = made.iter().find(|m| m.0 == key) {
                            return m.1;
                        }
                        let words = rounded::direct_to(rows as u32, (cols / 32) as u32, form, of[part], Rows::Expert { at: at as u32, vec4 }, false, out);
                        // What it only reads said so, so that down waits for nothing that runs beside it (`Grouped::shared`).
                        let bindings = [0, 1, 2, 3, 4].map(|i| wgpu::BufferBindingType::Storage { read_only: i != 3 });
                        let made_in = crate::reel::in_subgroups_of(form.lanes() % crate::mma::WAVE, || gpu.spirv_kernel_reading(&words, &bindings));
                        let kernel = add(&mut pipes, made_in, format!("16 bits {form} {:?} {rows} x {cols}", of[part]));
                        made.push((key, kernel));
                        kernel
                    }))
                })
                .collect();
            let halve = [0.0, 1.0].map(|tables| add(&mut pipes, gpu.kernel(&rounded::halve(), &[("ROW", f(d / 4)), ("TABLES", tables), ("TILED", 0.0)]), "inputs to 16 bits".into()));
            let sum = add(&mut pipes, gpu.kernel(rounded::SUM, &[("D", f(d)), ("USED", f(used))]), "the sum of 16-bit outputs".into());
            (parts, halve, sum, [gate_form, down_form])
        });
        let long = match many_units {
            Some(parts) => {
                let many = crate::mma::way().many;
                let (rt, pt) = (many.rt as usize, many.pt as usize);
                Some(batch::LongParts { from: crate::mma::many_from(), parts, column: [pt; 2], tiles: [[ff.div_ceil(rt) as u32, 1], [d.div_ceil(rt) as u32, 1]] })
            }
            None => kq_experts.as_ref().and_then(|kx| own_long(kx, &mut pipes, &mut kinds, &mut labels)),
        };
        let long_alt = kq_alt.as_ref().filter(|_| !units_take_experts).and_then(|kx| own_long(kx, &mut pipes, &mut kinds, &mut labels));
        if let Some(taken) = set.step.taken(std::env::var_os("KEYHOLE_STEP_SHAPES").is_some()) {
            println!("  a written token's kernels in shapes of their own (KEYHOLE_STEP_SHAPES=0: as built): {taken}");
        }
        // The buffers each bind group binds, in order, so that a pass's second half-run can bind
        // the same on its own rows (`Split`).
        // KEYHOLE_KVRAM: the caches and the pools (kvram.rs), before VRAM's room for experts is reckoned.
        let mut kvram = kv_kernels.map(|kernels| super::kvram::KvRam::new(&gpu, kernels, layers, z.attention, ctx, kv_slots.unwrap_or(0), kv * dim * if kv16 { 2 } else { 4 }, blocks, max));
        let bound: std::cell::RefCell<std::collections::HashMap<BindGroup, Vec<Buffer>>> = Default::default();
        let bind = |kernel: usize, buffers: &[&Buffer]| {
            let bind = gpu.bind(&pipes[kernel], buffers);
            bound.borrow_mut().insert(bind.clone(), buffers.iter().map(|&b| b.clone()).collect());
            bind
        };
        let job = |kernel: usize, buffers: &[&Buffer], grid: [u32; 3], per: Per| Job { kernel, bind: bind(kernel, buffers), grid, per, bytes: 0, batch: None, alt: None };
        // A job whose kernel or grid differs by the set of shapes (twin.rs): the second set's beside the first's.
        let job2 = |kernels: Two<usize>, buffers: &[&Buffer], grids: Two<[u32; 3]>, per: Per| job(kernels[0], buffers, grids[0], per).or((kernels[1] != kernels[0] || grids[1] != grids[0]).then(|| job(kernels[1], buffers, grids[1], per)));
        // Jobs for each set of shapes, `f(0)` and `f(1)`, the second beside the first where it differs (`union`).
        let twice = |f: &dyn Fn(usize) -> Vec<Job>| -> Vec<Job> {
            let first = f(0);
            if two { union(first, f(1)) } else { first }
        };
        // A fetch (`fetches`): `bytes` of `w` read into the card's cache by k::fetch's `kernel`, for
        // a step and a short run, each with a sink of its own, so that wgpu puts no barrier before it.
        let fetch_job = |kernel: usize, w: &Buffer, bytes: usize| job(kernel, &[w, &gpu.storage(256)], [FETCH_GROUPS.min((bytes.min(w.size() as usize)).div_ceil(32768) as u32), 1, 1], Per::Upto(SHORT));
        let threads = |n: usize| [n.div_ceil(64) as u32, 1, 1];
        let streams_ = [streams as u32, 1, 1];

        // Buffers every layer shares: a row for each of `max` positions, of these widths in this
        // order. Lent (KEYHOLE_LEND), all on one block of VRAM (`lay_out`), whose slots in the
        // rows' part for positions past LEND_FROM hold experts while no longer piece runs (`Lend`);
        // the block's first byte is the first of its slots, and it starts zeroed, as the rows do.
        let widths = row_widths(&z, ctx);
        let block = (lend_to > LEND_FROM).then(|| {
            let (at, bytes, holes) = lay_out(&widths.map(|w| w * 4), max, LEND_FROM, store.expert_bytes(), PAGE);
            let limit = gpu.device.limits().max_storage_buffer_binding_size as u64;
            assert!(bytes <= limit, "the batch's rows for {max} positions take {bytes} bytes of VRAM lent, and one binding holds {limit}: KEYHOLE_LEND asks for too many");
            let memory = gpu.block(bytes);
            let (whole, whole_raw) = gpu.alias_raw(memory, 0, bytes);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.clear_buffer(&whole, 0, None);
            gpu.barrier(&mut enc); // before anything uses a row on it
            gpu.submit([enc.finish()]);
            (memory, at, bytes, holes, whole, whole_raw)
        });
        let made_rows = std::cell::Cell::new(0);
        let row_bytes: std::cell::RefCell<Vec<(Buffer, u64)>> = Default::default(); // each, with its bytes a position (`Split`)
        let rows_of = |count: usize| {
            let i = made_rows.replace(made_rows.get() + 1);
            assert_eq!(widths[i], count, "the batch's rows are made in another order than their widths are given");
            let rows = match &block {
                None => gpu.storage((max * count * 4) as u64),
                Some((memory, at, ..)) => gpu.alias(*memory, at[i], (max * count * 4) as u64),
            };
            row_bytes.borrow_mut().push((rows.clone(), count as u64 * 4));
            rows
        };
        let floats = |count: usize| gpu.storage(count as u64 * 4);
        let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        // A product's job, y = W x, for the run `pp` tells of: the step's kernel, a short run's
        // on the step's grid of rows, and the batch's. Runs of 5 and 6 take the kernel of runs of
        // 2, three workgroups a row, and runs of 7 and 8 the kernel of runs of 4, two a row: the
        // kernel of TB positions computes 8 for them. At Qwen4-35B-A3B's shapes kbench took a run
        // of 5's layers with their experts from 14.9 to 13.95 ms and a run of 6's from 15.9 to
        // 14.9, two runs of 7's from 16.64 and 16.75 to 16.33 and 16.68, and two runs of 8's from
        // 17.77 and 17.40 to 17.21 and 17.14, the same bits. The output matrix (the vocabulary's rows) keeps the kernel of TB positions
        // for runs of 5 to 8: with the run of 2's it took 1.48 ms for 1.28 in a checking run of 5
        // on the engine, and with the run of 4's, alone in kbench, 1.44 and 1.56 ms for 1.40 and
        // 1.47 in runs of 7 and 8 (results/writing.md, the ninth and tenth passes).
        // Whether the layer whose jobs are made is one that a piece read in 16 bits (KEYHOLE_READ16, mma::rounded; `ROUNDED`) has in 16 bits.
        let rounding = std::cell::Cell::new(false);
        // A product's kernel for such a piece, where that is another than an exact piece's: in 16 bits, or nearly exact.
        let fast_of = |half: Option<(usize, [u32; 3])>, near: Option<(usize, [u32; 3])>| half.filter(|_| rounding.get()).or(near);
        // A product's kernels for long pieces, as a job has them.
        let long_of = |exact: Option<(usize, [u32; 3])>, fast: Option<(usize, [u32; 3])>| -> Vec<(usize, usize, [u32; 3])> {
            let upto = |most: usize, of: Option<(usize, [u32; 3])>| of.map(|(kernel, grid)| (most, kernel, grid));
            [upto(if fast.is_some() { ROUNDED - 1 } else { usize::MAX }, exact), upto(usize::MAX, fast.filter(|_| exact.is_some()))].into_iter().flatten().collect()
        };
        let prod_one = |pp: &Buffer, p: Product, w: &Buffer, x: &Buffer, y: &Buffer| Job {
            kernel: p.shapes[0].map_or(p.step, |s| s.0),
            bind: bind(p.shapes[0].map_or(p.step, |s| s.0), &[pp, w, x, y]),
            grid: p.shapes[0].map_or([1, 256, p.lines.div_ceil(256) as u32], |s| s.1),
            per: Per::X,
            bytes: w.size(),
            batch: Some({
                let (six, eight) = if p.rows < 100_000 { ((p.pair, 2), (p.quad, 4)) } else { ((p.short, k::TB), (p.short, k::TB)) };
                // Runs of mma::from() positions or more in the long piece's kernel, where the product has one.
                let batch = (if p.mma.is_some() { crate::mma::from() - 1 } else { usize::MAX }, p.batch, p.tiles, p.wide);
                let runs = [(2, p.pair, p.lines, 2), (4, p.quad, p.lines, 4), (6, six.0, p.lines, six.1), (8, eight.0, p.lines, eight.1), (SHORT, eight.0, p.lines, eight.1), batch].into_iter().enumerate().map(|(i, (most, kernel, lines, t))| {
                    let (kernel, grid) = p.shapes.get(i + 1).copied().flatten().unwrap_or((kernel, [t as u32, 256, lines.div_ceil(256) as u32]));
                    (most, kernel, grid)
                });
                runs.chain(long_of(p.mma, fast_of(p.half, p.near))).map(|(most, kernel, grid)| (most, kernel, bind(kernel, &[pp, w, x, y]), grid)).collect()
            }),
            alt: None,
        };
        let prod_on = |pp: &Buffer, p: Two<Product>, w: &Buffer, x: &Buffer, y: &Buffer| prod_one(pp, p[0], w, x, y).or((p[1] != p[0]).then(|| prod_one(pp, p[1], w, x, y)));
        let prod = |p: Two<Product>, w: &Buffer, x: &Buffer, y: &Buffer| prod_on(&params, p, w, x, y);
        // The same for a product over K-quants or IQ4_XS (quants.rs `KProduct`), runs of
        // mma::from() positions or more in the long piece's kernel where it has one.
        let kjob_one = |p: super::quants::KProduct, w: &Buffer, x: &Buffer, y: &Buffer| Job {
            kernel: p.step,
            bind: bind(p.step, &[&params, w, x, y]),
            grid: [1, p.grid[0], p.grid[1]],
            per: Per::X,
            bytes: w.size(),
            batch: Some({
                let mut runs: Vec<_> = p.runs.into_iter().filter(|run| run.0 > 0).collect();
                let long = long_of(p.mma, fast_of(p.half, p.near));
                if !long.is_empty() {
                    runs.last_mut().expect("a batch's kernel").0 = crate::mma::from() - 1;
                    runs.extend(long);
                }
                runs.into_iter().map(|(most, kernel, grid)| (most, kernel, bind(kernel, &[&params, w, x, y]), grid)).collect()
            }),
            alt: None,
        };
        let kjob = |p: Two<super::quants::KProduct>, w: &Buffer, x: &Buffer, y: &Buffer| kjob_one(p[0], w, x, y).or((p[1] != p[0]).then(|| kjob_one(p[1], w, x, y)));
        // A fixed weight's job in the packing `t` it has (`ByPacking`): a K-quant's product, BF16's or Q8_0's.
        let fixed = |by: &ByPacking, t: u32, w: &Buffer, x: &Buffer, y: &Buffer| match crate::kquants::Kq::dense(t) {
            Some(kind) => kjob(by.k.iter().find(|p| p.0 == kind).expect("a product for every K-quant of the tensor").1, w, x, y),
            None if t == gguf::BF16 => prod(by.bf16.expect("a product of the tensor in BF16"), w, x, y),
            None => prod(by.q8.expect("a product of the tensor in Q8_0"), w, x, y),
        };
        let (moe_gpu, act_experts) = (rows_of(d), rows_of(SLOTS * ff)); // the VRAM experts' weighted sum, and their activations
        let routed = gpu.storage((max * 112) as u64); // [position] kernels::ROUTED: written by `pick`
        let mask = gpu.weights(&vec![0xff; layers * MASKS as usize]); // every layer's router may pick every expert: exact
        let rule = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST); // what stands in for an expert not held: zero, the best held one
        let (x, n, c, a, g_up) = (rows_of(dd), rows_of(dd), rows_of(low + inject), rows_of(low), rows_of(dd));
        let (w_attn, w_ffn, h, y, hm) = (rows_of(inject), rows_of(inject), rows_of(d), rows_of(d), rows_of(d));
        // A mixer's low-rank step, up product (weights `w`) and output into `out`, for the run
        // `pp` tells of, in one job (k::mixer_up, `fused`): a workgroup a position and element for
        // a step and a short run, none for a batch's piece, which takes the three jobs it stands
        // for (`Job::long`). Its inject rows' w_s go to `inject_w`.
        let mixed = |pp: &Buffer, fused: usize, w: &Buffer, inject_w: &Buffer, out: &Buffer| {
            let (bind, z) = (bind(fused, &[pp, w, &c, out, &n, inject_w]), d.div_ceil(256) as u32);
            Job { kernel: fused, bind: bind.clone(), grid: [1, 256, z], per: Per::X, bytes: w.size(), batch: Some(vec![(SHORT, fused, bind.clone(), [1, 256, z]), (usize::MAX, fused, bind, [1, 0, 0])]), alt: None }
        };
        // A kernel that does for a step and a short run what several do otherwise (step_shapes.rs `fused`), none for the
        // runs that keep those (`Job::but`). `on`: its bindings.
        let fused_job = |runs: &[(usize, usize, [u32; 3])], w: &Buffer, on: &dyn Fn(usize) -> BindGroup| {
            let (_, step, [_, y, z]) = runs[0];
            let batch = runs[1..].iter().map(|&(most, kernel, grid)| (most, kernel, on(kernel), grid)).chain([(usize::MAX, step, on(step), [1, 0, 0])]).collect();
            Job { kernel: step, bind: on(step), grid: [1, y, z], per: Per::X, bytes: w.size(), batch: Some(batch), alt: None }
        };
        // The same of an up product in a K-quant, in the shapes chosen for the card (quants.rs `kmixer_up`).
        let mixed_k = |pp: &Buffer, runs: &[(usize, usize, [u32; 3])], w: &Buffer, inject_w: &Buffer, out: &Buffer| fused_job(runs, w, &|kernel: usize| bind(kernel, &[pp, w, &c, out, &n, inject_w]));
        // A projection's two parts, each in its packing (`fixed`'s jobs, for each set of shapes); with a kernel of the two in
        // one among `joined` (`joined_runs`) that kernel's job for the runs it has, and the parts' own for the others.
        let fixed_one = |by: &ByPacking, t: u32, i: usize, w: &Buffer, x: &Buffer, y: &Buffer| match crate::kquants::Kq::dense(t) {
            Some(kind) => kjob_one(by.k.iter().find(|p| p.0 == kind).expect("a product for every K-quant of the tensor").1[i], w, x, y),
            None if t == gguf::BF16 => prod_one(&params, by.bf16.expect("a product of the tensor in BF16")[i], w, x, y),
            None => prod_one(&params, by.q8.expect("a product of the tensor in Q8_0")[i], w, x, y),
        };
        let two_parts = |bys: [&ByPacking; 2], ts: [u32; 2], joined: &[([u32; 2], Two<Option<Vec<(usize, usize, [u32; 3])>>>)], ws: [&Buffer; 2], x: &Buffer, y: &Buffer| -> Vec<Job> {
            let runs = joined.iter().find(|j| j.0 == ts).map(|j| &j.1);
            twice(&|i| {
                let parts = [0, 1].map(|part| fixed_one(bys[part], ts[part], i, ws[part], x, y));
                match runs.and_then(|runs| runs[i].as_ref()) {
                    Some(runs) => parts.into_iter().map(|j| j.but(runs)).chain([fused_job(runs, ws[0], &|kernel: usize| bind(kernel, &[&params, ws[0], x, y, ws[1]]))]).collect(),
                    None => parts.into(),
                }
            })
        };
        // A batch's pieces' job of a mixer's up product (weights `w`) and its output into `out` in one kernel (quants.rs
        // `kmixer_long`), for the runs of more than `least` positions and up to `most`: no workgroups for any other.
        let long_up = |(kernel, grid): (usize, [u32; 3]), least: usize, most: usize, w: &Buffer, out: &Buffer| {
            let bind = bind(kernel, &[&params, w, &a, out, &n]);
            let none = |most: usize| (most, kernel, bind.clone(), [1, 0, 0]);
            let mut batch = vec![none(least), (most, kernel, bind.clone(), grid)];
            if most < usize::MAX {
                batch.push(none(usize::MAX));
            }
            Job { kernel, bind: bind.clone(), grid: [1, 0, 0], per: Per::X, bytes: w.size(), batch: Some(batch), alt: None }
        };
        // A mixer's jobs (its low-rank step, up product and output, then the short runs' kernel of the three in one if it
        // has one) with those jobs behind them for the pieces `mixed`'s kernels take: a long piece's the runs that its
        // kernel takes of the product (`has_long`: of mma::from() positions or more), the batch's the shorter ones of
        // quants::MIXED_FROM positions or more. The product's and the output's own jobs are left the rest (`Job::not_for`): a piece read in 16 bits too,
        // where the product has a kernel for it (`fast`).
        let with_long = |mut jobs: Vec<Job>, mixed: super::quants::KMixed, (has_long, fast): (bool, bool), w: &Buffer, out: &Buffer| -> Vec<Job> {
            let short_of = if has_long { crate::mma::from() - 1 } else { usize::MAX }; // the longest run of the batch's
            let least = (super::quants::MIXED_FROM - 1).max(SHORT);
            let taken = [mixed.batch.filter(|_| short_of > least).map(|kernel| (kernel, least, short_of)), mixed.long.filter(|_| has_long).map(|kernel| (kernel, short_of, if fast { ROUNDED - 1 } else { usize::MAX }))];
            for (kernel, least, most) in taken.into_iter().flatten() {
                jobs = jobs.into_iter().enumerate().map(|(at, j)| if at == 1 || at == 2 { j.not_for(least, most) } else { j }).collect();
                jobs.push(long_up(kernel, least, most, w, out));
            }
            jobs
        };
        // Each of a mixer's kernels of the up product and the output in one (`mixed`) where it writes, on this card with
        // this driver, every word that the product's kernel for such a run (`batch`, `long`) and then `combine` write: for
        // 16 positions of numbers made here, on the model's own matrix `w`. One that writes another word is left out (its
        // runs keep the two kernels), and the load says so.
        let fused_same = |[batch, long]: [Option<(usize, [u32; 3])>; 2], mixed: super::quants::KMixed, w: &Buffer| -> super::quants::KMixed {
            if mixed == Default::default() {
                return mixed;
            }
            let count = 16usize;
            let numbers = |n: usize, seed: u64| gpu.weights(bytes(&crate::search::bench::numbers(n, 1.0, seed)));
            let (a, n, g) = (numbers(count * low, 81), numbers(count * dd, 82), gpu.storage((count * dd * 4) as u64));
            let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
            gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
            // What `steps` (each a kernel, its buffers and its grid for one position a workgroup in x) write into `out`.
            let written = |steps: &[(usize, Vec<&Buffer>, [u32; 3])], out: &Buffer| -> Vec<u32> {
                let binds: Vec<BindGroup> = steps.iter().map(|(kernel, buffers, _)| gpu.bind(&pipes[*kernel], buffers)).collect();
                let steps: Vec<crate::search::bench::Step> = steps.iter().zip(&binds).map(|((kernel, _, g), bind)| (&pipes[*kernel], bind, (g[0], g[1], g[2]))).collect();
                crate::search::bench::read_back(&gpu, &steps, out, count * d)
            };
            let over = |[t, y, z]: [u32; 3]| [count.div_ceil(t as usize) as u32, y, z];
            let same = |product: (usize, [u32; 3]), fused: (usize, [u32; 3])| {
                let (h, h_fused) = (gpu.storage((count * d * 4) as u64), gpu.storage((count * d * 4) as u64));
                let want = written(&[(product.0, vec![&pos, w, &a, &g], over(product.1)), (combine, vec![&n, &g, &h], [d.div_ceil(64) as u32, count as u32, 1])], &h);
                let got = written(&[(fused.0, vec![&pos, w, &a, &h_fused, &n], over(fused.1))], &h_fused);
                want == got && want.iter().any(|&word| word != 0)
            };
            let checked = super::quants::KMixed { batch: mixed.batch.filter(|&fused| batch.is_some_and(|product| same(product, fused))), long: mixed.long.filter(|&fused| long.is_some_and(|product| same(product, fused))) };
            if checked != mixed {
                println!("  a mixer's up product and its output in one kernel write other words on this card than the two kernels ({}): those stay", [("a batch's", mixed.batch != checked.batch), ("a long piece's", mixed.long != checked.long)].iter().filter(|w| w.1).map(|w| w.0).collect::<Vec<_>>().join(", "));
            }
            checked
        };
        // The kernels a K-quant's product takes for a batch's run of 16 positions, as its job does (`kjob_one`), and for a long one.
        let k_kernels = |p: &super::quants::KProduct| [p.runs.iter().find(|run| run.0 >= 16).map(|&(_, kernel, grid)| (kernel, grid)), p.mma];
        let (mut attn_checked, mut ffn_checked): (Option<Two<super::quants::KMixed>>, Option<Two<super::quants::KMixed>>) = (None, None);
        let (p, u, o) = (rows_of(row), rows_of(channels), rows_of(values * dk));
        let (qkv, q, att) = (rows_of(qkv_row), rows_of(heads * dim), rows_of(heads * dim));
        let (iqk, iq, chosen) = (rows_of(5 * 128), rows_of(4 * 128), rows_of(blocks)); // the indexer's
        let scores = rows_of(score_row); // and every block's score
        let att_scores = floats(SHORT * heads * (4 * blocks + 3)); // the attention's scores, likewise (k::ATT_SCORES)
        let (att_parts, att_sums) = (floats(SHORT * heads * 4 * dim), floats(SHORT * heads)); // k::attend_class's sums of a class, and its exponentials' sums
        let score_groups = scores_own.map(|own| [own.map_or_else(|| k::attend_groups(heads, kv, blocks), |own| k::attend_scores_groups(heads / kv, blocks, own)) as u32, 1, kv as u32]);
        let class_groups = class_own.map(|own| [(4 * heads / own.map_or(1, |(own, ..)| own)) as u32, 1, 1]);
        let route_out = rows_of(experts + 1);
        let (gu, act, fsh) = (rows_of(2 * ff), rows_of(ff), rows_of(d));
        let outer = [x.clone(), w_ffn.clone(), fsh.clone(), moe_gpu.clone(), route_out.clone()];
        // cpu_in in VRAM the CPU writes, where the card has it and no block of rows is lent: a run in
        // one piece's CPU part writes its sums there, and the join copies nothing (encode.rs `join_bar`).
        let bar_in = (encode::join_bar() && block.is_none() && gpu.has_mapped_vram()).then(|| gpu.vram_mapped((max * d * 4) as u64)).flatten();
        let (cpu_in, cpu_bar) = match bar_in {
            Some((buffer, _, _, at)) => {
                let i = made_rows.replace(made_rows.get() + 1);
                assert_eq!(widths[i], d, "the batch's rows are made in another order than their widths are given");
                row_bytes.borrow_mut().push((buffer.clone(), d as u64 * 4));
                (buffer, Some(at))
            }
            None => (rows_of(d), None),
        };
        let picked = rows_of(3 * used);
        let (ple_in, ple_out, ple_cs, ple_gates, hist) = (rows_of(d), rows_of(dd + d), rows_of(dd), rows_of(streams), floats(9 * dd));
        let rope = gpu.weights(bytes(&rope_table(float("rope.freq_base"), 64, ctx)));
        let (turns, image_token) = (frequencies(float("rope.freq_base"), 64), int("ple.image_token_id") as u32);
        let (logits_buffer, record_buffer, h_out) = (floats(vocab), floats(1), floats(d)); // the record's room is made when `record` is first used (`record_room`)
        // KEYHOLE_PAIRS (pairs.rs): the rows a pair's second piece keeps of its own (the router's
        // outputs, w′, the picks, their table), made before the hot set is sized.
        let pair_rows = super::pairs::asked().then(|| [floats(max * (experts + 1)), floats(max * inject), floats(max * 3 * used), gpu.storage((max * 112) as u64)]);
        // And where A's CPU sum is in VRAM the CPU writes (`cpu_bar`), B's own there too, so that each piece's CPU part
        // writes its sums straight into its own, the GPU copying none (batch.rs `piece_bar`): 8 KB a position.
        let cpu_in2 = (pair_rows.is_some() && cpu_bar.is_some() && super::batch::piece_bar_asked()).then(|| gpu.vram_mapped((max * d * 4) as u64)).flatten();
        // A long piece's h′ into RAM the CPU reads it from (batch.rs `LongX`): 8 KB a position for each of a pair's two pieces.
        let long_x = (super::batch::long_x_asked() && max >= super::LONG).then(|| super::batch::LongX {
            host: [0, 1].map(|_| {
                let (buffer, at) = gpu.host_storage((max * d * 4) as u64, true);
                (buffer, at as usize)
            }),
        });
        // The output's inputs: one position's rows (`Rows::last`).
        let last: Vec<(Buffer, Buffer, u64)> = [(&x, dd), (&fsh, d), (&route_out, experts + 1), (&moe_gpu, d), (&cpu_in, d), (&w_ffn, inject)].iter().map(|&(from, count)| (from.clone(), floats(count), count as u64 * 4)).collect();
        let mut state = vec![hist.clone()];
        let mut raws = vec![]; // each attention layer's ring of raw keys
        let mut pooleds = vec![]; // and its pooled keys (`park`)
        let mut late = vec![]; // each attention layer's runs on its keys and values: the layer, their two places in its `rest`, the norms

        // KEYHOLE_FETCH_IN=0: no part of a token mixer's input matrix beside the mixer's up product, as before (`fetches`).
        let fetch_input = std::env::var_os("KEYHOLE_FETCH_IN").is_none_or(|v| v != "0");
        // Whether an attention layer's input product runs beside its indexer's choice: neither reads what the other writes,
        // so no barrier goes between them, and the choice, one workgroup a position whose barriers follow one another (12
        // to 15 us), waits while the product reads the card's memory. KEYHOLE_BESIDE=0: the product before the indexer.
        let beside = std::env::var_os("KEYHOLE_BESIDE").is_none_or(|v| v != "0");
        // A long piece's turns through a mixer's first two kernels (`mixer_turns`), on the bindings of the write-back's kernel (0: the
        // first layer's, 1: after the MoE, 2: after the token mixer) and the down product's weights: behind those two jobs,
        // which are then left without such pieces.
        let in_turns = |which: usize, back: &[&Buffer], down: &Buffer| -> Vec<Job> {
            (mixer_turns.iter().enumerate())
                .flat_map(|(i, (backs, product, grid))| {
                    let on = bind(*product, &[&params, down, &n, &c]);
                    let batch = vec![(turns_past, *product, on.clone(), [1, 0, 0]), (usize::MAX, *product, on.clone(), *grid)];
                    [job(backs[which], back, streams_, Per::Turn(turns_past, i * TURN, TURN)), Job { kernel: *product, bind: on, grid: [1, 0, 0], per: Per::None, bytes: 0, batch: Some(batch), alt: None }]
                })
                .collect()
        };
        let but_turns = |j: Job| j.not_for(turns_past, usize::MAX);
        // A long piece's numbers in 16 bits (`mixers16`): the down product's parts, the low-rank step's outputs; h, h′ and a token mixer's output beside those in
        // f32, for the products that read them, and h′ of a pair's second piece. The normed streams take half of their own rows.
        let past = ROUNDED - 1; // the runs past it are the pieces read in 16 bits
        let in16 = read16.then(|| {
            let of = |count: usize| gpu.storage((max.next_multiple_of(16) * count * 2) as u64); // whole tiles of positions
            (gpu.storage((max * crate::mma::rounded::PARTS as usize * (low + inject) * 4) as u64), of(low), [of(d), of(d), of((values * dk).max(heads * dim))], of(d))
        });
        // h′ in 16 bits as the experts by expert take it, of each piece of a pair: made with h′, so that the experts' first kernels wait for nothing.
        let experts16 = rounded_parts.is_some().then(|| [0, 1].map(|_| gpu.storage((max * d * 2) as u64)));
        // The indexer's queries in 16 bits, and what the delta rule's prep leaves its walk.
        let queries16 = scores16.map(|_| gpu.storage((max.next_multiple_of(16) * 4 * 128 * 2) as u64));
        let between16 = delta16.map(|_| gpu.storage(crate::mma::delta16::chunks(max, held) as u64 * crate::mma::delta16::room(keys as u32, values as u32) as u64 * 16));
        // A mixer of a long piece: its write-back `back` on `on`, its down product and low-rank step, its up product with the output into `out` and `halves`.
        let mixer16 = |back: usize, on: &[&Buffer], kernels: [(usize, [u32; 3]); 2], weights: [&Buffer; 2], inject_w: &Buffer, out: &Buffer, halves: &Buffer| -> Vec<Job> {
            let (c, a, ..) = in16.as_ref().expect("a long piece's rows in 16 bits");
            let long = |(kernel, grid): (usize, [u32; 3]), on: BindGroup, w: &Buffer| Job { kernel, bind: on.clone(), grid: [1, 0, 0], per: Per::X, bytes: w.size(), batch: Some(vec![(past, kernel, on.clone(), [1, 0, 0]), (usize::MAX, kernel, on, grid)]), alt: None };
            vec![
                job(back, on, streams_, Per::PastBy(past, 1, 0)),
                long(kernels[0], bind(kernels[0].0, &[&params, weights[0], &n, c]), weights[0]),
                job(lowrank16.expect("the low-rank step's kernel"), &[&params, c, a, inject_w], [1, 1, 1], Per::PastBy(past, 1, 0)),
                long(kernels[1], bind(kernels[1].0, &[&params, weights[1], a, out, &n, halves]), weights[1]),
            ]
        };
        // Products' jobs whose long piece's kernel takes its input as 16-bit floats, where there is one: on those that the mixers left (`made`), else with the
        // kernel before them that makes them.
        let in_halves = |list: Vec<Job>, made: &mut Vec<Buffer>| -> Vec<Job> {
            let Some((_, _, [h16, hm16, wide16], _)) = &in16 else { return list };
            let twins = [(&h, h16, d), (&hm, hm16, d), (&o, wide16, values * dk), (&att, wide16, heads * dim)];
            let mut out = vec![];
            for mut j in list {
                let last = j.batch.as_ref().and_then(|many| many.last()).filter(|last| last.0 == usize::MAX).cloned();
                let swap = last.and_then(|(_, kernel, on, _)| {
                    let (_, kernel, grid) = *halves_of.borrow().iter().find(|h| h.0 == kernel)?;
                    let buffers = bound.borrow().get(&on)?.clone();
                    let twin = *twins.iter().find(|t| *t.0 == buffers[2])?;
                    Some((kernel, grid, buffers, twin))
                });
                if let Some((kernel, grid, buffers, (x, to, wide))) = swap {
                    if !made.contains(x) {
                        let halver = halvers.iter().find(|h| h.0 == wide).expect("a kernel for the width").1;
                        out.push(job(halver, &[&params, x, to], [1, 1, 1], Per::PastBy(past, 1, 0)));
                        made.push(x.clone());
                    }
                    *j.batch.as_mut().and_then(|many| many.last_mut()).expect("a long piece's kernel") = (usize::MAX, kernel, bind(kernel, &[&buffers[0], &buffers[1], to, &buffers[3]]), grid);
                }
                out.push(j);
            }
            out
        };
        let (mut layer, mut routers, mut hist_at, mut hist_kept) = (vec![], vec![], (0, 0), None);
        let mut reads = vec![]; // [layer]: the weights its kernels up to the picks read, in their order (`WarmUp`)
        for l in 0..layers {
            rounding.set(read16 && l >= crate::mma::rounded::first_layer());
            let mut read = vec![];
            let mut weights = |list: &[&str], typ| {
                let turn = (list == ["attn_qkv_gate.weight"] && crate::kquants::Kq::dense(typ).is_some_and(turned)).then_some((qkvz, d));
                load_lying(&g, &mut file, &gpu, &list.iter().map(|s| format!("blk.{l}.{s}")).collect::<Vec<_>>(), typ, turn)
            };
            // Steps 1 and 2: the write-back of the MoE before (or the embedding), the n-gram
            // update at layer 1, the first mixer.
            let attn_norm = weights(&["hc_attn_norm.weight"], gguf::F32)?;
            let back = [&x, &fsh, &route_out, &moe_gpu, &cpu_in, &w_ffn, &attn_norm, &n];
            let mut mixer = vec![job2(if l == 0 { first } else { after_moe }, &back, [streams_; 2], Per::Y)];
            if l == ple_layer {
                let kv_weights = weights(&["ple_key.weight", "ple_value.weight"], ple_t)?;
                let norms = weights(&["ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight", "hc_attn_norm.weight"], gguf::F32)?;
                let conv_weights = weights(&["ple_conv1d.weight"], gguf::F16)?;
                mixer.push(prod(ple_kv, &kv_weights, &ple_in, &ple_out));
                read.push(kv_weights.clone());
                mixer.push(job(ple_c, &[&x, &ple_out, &norms, &ple_gates, &ple_cs], streams_, Per::Y));
                mixer.push(job(ple_x, &[&x, &ple_out, &norms, &conv_weights, &hist, &ple_gates, &ple_cs, &n], streams_, Per::Y));
                hist_at = (l, mixer.len());
                mixer.push(job(ple_hist, &[&params, &hist, &ple_cs], threads(dd), Per::None));
                let kept = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                hist_kept = Some((job(ple_hist, &[&kept, &hist, &ple_cs], threads(dd), Per::None), kept));
            }
            let (down, up) = (weights(&["hc_attn_down_inject.weight"], gguf::Q8_0)?, weights(&["hc_attn_up.weight"], attn_up_k.map_or(gguf::Q8_0, |(kind, _)| kind.typ()))?);
            mixer.push(prod(attn_down, &down, &n, &c));
            // (Not in the n-gram layer, whose update stands between the two.)
            if !mixer_turns.is_empty() && l != ple_layer {
                mixer = mixer.into_iter().map(but_turns).chain(in_turns((l > 0) as usize, &back, &down)).collect();
            }
            let after_down = mixer.len(); // where the indexer's fetch goes (`fetches`)
            match attn_up_k {
                None => {
                    let long = *attn_checked.get_or_insert_with(|| both(two, |i| fused_same([None, attn_up[i].mma], attn_long[i], &up)));
                    mixer.extend(twice(&|i| {
                        let three = vec![job(lowrank, &[&c, &a, &w_attn], threads(low + inject), Per::Y).long(), prod_one(&params, attn_up[i], &up, &a, &g_up).long(), job(combine, &[&n, &g_up, &h], threads(d), Per::Y).long()];
                        with_long(three, long[i], (attn_up[i].mma.is_some(), fast_of(attn_up[i].half, attn_up[i].near).is_some()), &up, &h)
                    }));
                    mixer.push(mixed(&params, fused_attn, &up, &w_attn, &h));
                }
                Some((_, p)) => {
                    let long = *attn_checked.get_or_insert_with(|| both(two, |i| fused_same(k_kernels(&p[i]), attn_long[i], &up)));
                    mixer.extend(twice(&|i| {
                        let three = [job(lowrank, &[&c, &a, &w_attn], threads(low + inject), Per::Y), kjob_one(p[i], &up, &a, &g_up), job(combine, &[&n, &g_up, &h], threads(d), Per::Y)];
                        let jobs = match &attn_mixed[i] {
                            None => three.into(),
                            Some(runs) => three.into_iter().map(|j| j.but(runs)).chain([mixed_k(&params, runs, &up, &w_attn, &h)]).collect(),
                        };
                        with_long(jobs, long[i], (p[i].mma.is_some(), fast_of(p[i].half, p[i].near).is_some()), &up, &h)
                    }))
                }
            }
            let mut made: Vec<Buffer> = vec![]; // what this layer's kernels have left in 16 bits
            if let (Some(kernels), Some(backs), true) = (mixers16[0], backs16, rounding.get() && l != ple_layer && mixer_turns.is_empty()) {
                mixer = mixer.into_iter().map(|j| j.not_for(past, usize::MAX)).collect();
                mixer.extend(mixer16(backs[(l > 0) as usize], &back, kernels, [&down, &up], &w_attn, &h, &in16.as_ref().expect("rows in 16 bits").2[0]));
                made.push(h.clone());
            }
            read.extend([down, up]);

            // Step 3: the token mixer.
            let input_w: Buffer; // the token mixer's input matrix, or its first part's
            let mut rest = vec![];
            if g.tensors.contains_key(&format!("blk.{l}.attn_q.weight")) {
                let copy = match &lean {
                    Some((dir, [.., q4, kv8])) => load_copy(&gpu, dir, &format!("blk.{l}.attn_q.weight"), 2 * heads * dim * d / 32)?.map(|copy| (copy, *q4, *kv8)),
                    None => None,
                };
                // The projection: one product of attn_q, attn_k and attn_v where the three are Q8_0; else one of each part
                // into the row, the query's (KEYHOLE_IQ4's copy, or attn_q in its packing), then the keys' and values'.
                let (q_t, kv_t, out_t) = (packing_of(l, "attn_q.weight").unwrap(), packing_of(l, "attn_k.weight").unwrap(), packing_of(l, "attn_output.weight").unwrap());
                let lean_kv8 = copy.as_ref().map(|c| c.2);
                lighter += copy.is_some() as usize;
                let mut w_in: Vec<(Job, Buffer)> = vec![];
                if copy.is_none() && q_t == gguf::Q8_0 && kv_t == gguf::Q8_0 {
                    let w = weights(&["attn_q.weight", "attn_k.weight", "attn_v.weight"], gguf::Q8_0)?;
                    w_in.push((prod(attn_in, &w, &h, &qkv), w));
                } else {
                    w_in.push(match copy {
                        Some((copy, q4, _)) => (prod(q4, &copy, &h, &qkv), copy),
                        None => {
                            let w = weights(&["attn_q.weight"], q_t)?;
                            (fixed(&attn_q_by, q_t, &w, &h, &qkv), w)
                        }
                    });
                    let w = weights(&["attn_k.weight", "attn_v.weight"], kv_t)?;
                    let job = match lean_kv8 {
                        Some(kv8) if kv_t == gguf::Q8_0 => prod(kv8, &w, &h, &qkv),
                        _ => fixed(&attn_kv_by, kv_t, &w, &h, &qkv),
                    };
                    w_in.push((job, w));
                }
                let (in_jobs, in_w): (Vec<Job>, Vec<Buffer>) = w_in.into_iter().unzip();
                input_w = in_w[0].clone();
                // The two parts in one kernel where the load has one (`two_parts`).
                let in_jobs = match in_w.len() == 2 && lean_kv8.is_none() {
                    true => two_parts([&attn_q_by, &attn_kv_by], [q_t, kv_t], &attn_joined, [&in_w[0], &in_w[1]], &h, &qkv),
                    false => in_jobs,
                };
                // With `beside` the indexer runs before these jobs, so h as 16-bit floats is there for it only if the mixer made it, not they.
                let mixed16 = made.contains(&h);
                let in_jobs = in_halves(in_jobs, &mut made);
                let (q_norm, k_norm) = (weights(&["attn_q_norm.weight"], gguf::F32)?, weights(&["attn_k_norm.weight"], gguf::F32)?);
                let w_out = weights(&["attn_output.weight"], out_t)?;
                // The indexer: its pooled keys are kept for every block, though it chooses nothing
                // until a position sees more blocks than it keeps; its raw keys in their ring.
                let idx_w = weights(&["indexer.q_proj.weight", "indexer.k_proj.weight"], gguf::BF16)?;
                if fetches() {
                    mixer.insert(after_down, fetch_job(fetch, &idx_w, usize::MAX));
                }
                let (idx_qnorm, idx_knorm) = (weights(&["indexer.q_norm.weight"], gguf::F32)?, weights(&["indexer.k_norm.weight"], gguf::F32)?);
                let (raw, pooled) = (floats(raw_ring * 128), floats(ctx.div_ceil(4) * 128));
                raws.push(raw.clone());
                pooleds.push(pooled.clone());
                // The attention's input product beside the indexer's choice (`beside`), or before the indexer.
                let mut in_jobs = in_jobs;
                if !beside {
                    rest.append(&mut in_jobs);
                }
                // The keys and values share their buffers with the VRAM experts, which are sized
                // once all else is loaded: the runs on them join then, at these places (below).
                let mut at_prep = rest.len();
                match idx16.filter(|_| if beside { mixed16 } else { made.contains(&h) }) {
                    Some((kernel, grid)) => {
                        let on = bind(kernel, &[&params, &idx_w, &in16.as_ref().expect("rows in 16 bits").2[0], &iqk]);
                        rest.push(Job { kernel, bind: on.clone(), grid: [1, 0, 0], per: Per::X, bytes: idx_w.size(), batch: Some(vec![(past, kernel, on.clone(), [1, 0, 0]), (usize::MAX, kernel, on, grid)]), alt: None });
                        rest.push(prod(idx_in, &idx_w, &h, &iqk).not_for(past, usize::MAX));
                    }
                    None => rest.push(prod(idx_in, &idx_w, &h, &iqk)),
                }
                rest.push(job(idx_prep, &[&params, &iqk, &idx_qnorm, &rope, &iq, &raw], [5, 1, 1], Per::Y));
                rest.push(job(idx_pool, &[&params, &raw, &idx_knorm, &rope, &pooled], [1, 1, 1], Per::X));
                match idx_scores_long {
                    Some(long) => {
                        rest.push(match idx_scores_short {
                            Some(short) => {
                                let on = bind(short, &[&params, &iq, &pooled, &scores]);
                                let runs = vec![(SHORT, short, on.clone(), [short_scores as u32, (score_row / k::LONG_WG) as u32, 1]), (usize::MAX, short, on, [1, 0, 0])];
                                // A step's too, unless KEYHOLE_STEP_SCORES=0.
                                match std::env::var_os("KEYHOLE_STEP_SCORES").is_some_and(|v| v == "0") {
                                    true => Job { batch: Some(runs), ..job(idx_scores, &[&params, &iq, &pooled, &scores], [(score_row / k::IDX_TILE) as u32, 1, 1], Per::Y) },
                                    false => Job { batch: Some(runs), ..job(short, &[&params, &iq, &pooled, &scores], [1, (score_row / k::LONG_WG) as u32, 1], Per::X) },
                                }
                            }
                            None => job(idx_scores, &[&params, &iq, &pooled, &scores], [(score_row / k::IDX_TILE) as u32, 1, 1], Per::Short),
                        });
                        let (on, grid) = ([&params, &iq, &pooled, &scores], [(score_row / k::LONG_WG) as u32, 1, 1]);
                        match (scores16.filter(|_| rounding.get()), &queries16) {
                            // Not in the first layers: it moves one block in 3,000 of those that are chosen, and at the third layer that alone parts a read from the exact one.
                            (Some((halve, units, per)), Some(q16)) => {
                                rest.push(job(long, &on, grid, Per::LongUpto(k::LONG_PER, past)));
                                rest.push(job(halve, &[&params, &iq, q16], [1, 1, 1], Per::PastBy(past, 16, 0)));
                                rest.push(job(units, &[&params, q16, &pooled, &scores], [(score_row / 16) as u32, 1, 1], Per::PastBy(past, per, 0)));
                            }
                            _ => rest.push(job(long, &on, grid, Per::LongBy(k::LONG_PER))),
                        }
                    }
                    None => rest.push(job(idx_scores, &[&params, &iq, &pooled, &scores], [(score_row / k::IDX_TILE) as u32, 1, 1], Per::Y)),
                }
                rest.push(job(idx_select, &[&params, &scores, &chosen], [1, 1, 1], Per::X));
                if beside {
                    rest.append(&mut in_jobs);
                }
                if fetches() && !beside {
                    rest.push(fetch_job(fetch_sel, &w_out, FETCH_SEL));
                }
                if beside {
                    at_prep = rest.len();
                }
                late.push((l, at_prep, rest.len(), q_norm, k_norm, w_out.clone()));
                rest.extend(in_halves(vec![fixed(&attn_out_by, out_t, &w_out, &att, &y)], &mut made));
                read.extend(in_w.into_iter().chain([idx_w, w_out]));
            } else {
                let copy = match &lean {
                    Some((dir, [qkvz4, ba8, ..])) => load_copy(&gpu, dir, &format!("blk.{l}.attn_qkv_gate.weight"), qkvz * d / 32)?.map(|copy| (copy, *qkvz4, *ba8)),
                    None => None,
                };
                // The projection: one product of attn_qkv_gate and ssm_beta_alpha where the two are Q8_0; else one of each
                // part into the row, attn_qkv_gate's (KEYHOLE_IQ4's copy, or in its packing: a K-quant in unsloth's files),
                // then ssm_beta_alpha's (BF16 in ISTA-DASLab's files).
                let (qkvz_t, ba_t, out_t) = (packing_of(l, "attn_qkv_gate.weight").unwrap(), packing_of(l, "ssm_beta_alpha.weight").unwrap(), packing_of(l, "ssm_out.weight").unwrap());
                let lean_ba8 = copy.as_ref().map(|c| c.2);
                lighter += copy.is_some() as usize;
                let mut w_in: Vec<(Job, Buffer)> = vec![];
                if copy.is_none() && qkvz_t == gguf::Q8_0 && ba_t == gguf::Q8_0 {
                    let w = weights(&["attn_qkv_gate.weight", "ssm_beta_alpha.weight"], gguf::Q8_0)?;
                    w_in.push((prod(linear_in, &w, &h, &p), w));
                } else {
                    w_in.push(match copy {
                        Some((copy, qkvz4, _)) => (prod(qkvz4, &copy, &h, &p), copy),
                        None => {
                            let w = weights(&["attn_qkv_gate.weight"], qkvz_t)?;
                            (fixed(&linear_qkvz_by, qkvz_t, &w, &h, &p), w)
                        }
                    });
                    let w = weights(&["ssm_beta_alpha.weight"], ba_t)?;
                    let job = match lean_ba8 {
                        Some(ba8) if ba_t == gguf::Q8_0 => prod(ba8, &w, &h, &p),
                        _ => fixed(&linear_ba_by, ba_t, &w, &h, &p),
                    };
                    w_in.push((job, w));
                }
                let (in_jobs, in_w): (Vec<Job>, Vec<Buffer>) = w_in.into_iter().unzip();
                input_w = in_w[0].clone();
                let in_jobs = match in_w.len() == 2 && lean_ba8.is_none() {
                    true => two_parts([&linear_qkvz_by, &linear_ba_by], [qkvz_t, ba_t], &linear_joined, [&in_w[0], &in_w[1]], &h, &p),
                    false => in_jobs,
                };
                let in_jobs = in_halves(in_jobs, &mut made);
                let w_conv = weights(&["ssm_conv1d.weight"], gguf::F32)?;
                let (a_neg, dt, norm) = (weights(&["ssm_a"], gguf::F32)?, weights(&["ssm_dt.bias"], gguf::F32)?, weights(&["ssm_norm.weight"], gguf::F32)?);
                let w_out = weights(&["ssm_out.weight"], out_t)?;
                let (window, s) = (floats(copies * 3 * channels), floats(held * values * dk * dk));
                rest.extend(in_jobs);
                match conv_long {
                    None if conv_in => rest.push(job(conv, &[&params, &p, &w_conv, &window, &u], threads(channels), Per::Past(longest_run))),
                    None => rest.push(job(conv, &[&params, &p, &w_conv, &window, &u], threads(channels), Per::None)),
                    Some((from, long, ring)) => {
                        rest.push(job(conv, &[&params, &p, &w_conv, &window, &u], threads(channels), if conv_in { Per::Between(longest_run, from - 1) } else { Per::Upto(from - 1) }));
                        rest.push(job(long, &[&params, &p, &w_conv, &window, &u], [channels.div_ceil(64) as u32, 1, 1], Per::PastBy(from - 1, 4, 0)));
                        rest.push(job(ring, &[&params, &p, &window], threads(channels), Per::Past(from - 1)));
                    }
                }
                // With one copy a run, each position's k̂, v, β and decay for the replay.
                let saved = one_copy.then(|| floats(longest_run * values * (2 * dk + 2)));
                let mut delta_in = vec![&params, if conv_in { &w_conv } else { &u }, &p, &a_neg, &dt, &norm, &s, &o];
                delta_in.extend(saved.as_ref());
                delta_in.extend(conv_in.then_some(&window));
                rest.push(job2(delta, &delta_in, [[values as u32, 1, 1]; 2], Per::Upto(few)));
                if let (Some(kernel), Some(saved)) = (replay_kernel, &saved) {
                    replay_binds.push(bind(kernel, &[&replay_params, saved, &s]));
                }
                let longest = chunked.map_or(usize::MAX, |(from, _)| from - 1); // the longest run before the chunks
                let piece_in = [&params, &u, &p, &a_neg, &dt, &norm, &s, &o];
                let heads = [values as u32, 1, 1];
                if let Some(pieces) = delta_pieces {
                    rest.push(job2(pieces, &piece_in, [heads; 2], Per::Between(few, longest)));
                }
                if let Some(runs) = delta_runs {
                    rest.push(job(runs, &piece_in, heads, Per::Between(few, if delta_chunks.is_some() { SHORT } else { longest })));
                }
                if let Some(chunks) = delta_chunks {
                    rest.push(job(chunks, &piece_in, heads, Per::Between(few, longest)));
                }
                if let Some((from, [prep, walk, norms])) = chunked {
                    let fast = delta16.zip(between16.as_ref()).filter(|_| rounding.get());
                    let (chunks, whole) = match fast {
                        Some(_) => (Per::BetweenBy(from - 1, past, k::DELTA_CHUNK, held - 1), Per::Between(from - 1, past)),
                        None => (Per::PastBy(from - 1, k::DELTA_CHUNK, held - 1), Per::Past(from - 1)),
                    };
                    rest.push(job(prep, &[&params, &u, &p, &a_neg, &dt], [values as u32, 1, 1], chunks));
                    rest.push(job(walk, &[&params, &u, &p, &s, &o], [(values * dk / k::DELTA_BLOCK) as u32, 1, 1], whole));
                    if let Some(((prep, walk, groups), between)) = fast {
                        rest.push(job(prep, &[&params, &u, &p, &a_neg, &dt, between], [values as u32, 1, 1], Per::PastBy(past, k::DELTA_CHUNK, held - 1)));
                        rest.push(job(walk, &[&params, &u, between, &s, &o], [groups, 1, 1], Per::Past(past)));
                    }
                    rest.push(job(norms, &[&p, &norm, &o], [values as u32, 1, 1], Per::PastBy(from - 1, 1, 0)));
                }
                if fetches() {
                    rest.push(fetch_job(fetch_out, &w_out, FETCH_OUT));
                }
                rest.extend(in_halves(vec![fixed(&linear_out_by, out_t, &w_out, &o, &y)], &mut made));
                state.extend([window, s]);
                // The delta rule's state is left out: which of its copies a run reads is known only when it runs.
                read.extend(in_w.into_iter().chain([w_conv, w_out]));
            }
            // Steps 4 to 6: the token mixer's write-back, the second mixer, the router, the
            // shared expert; the router's picks and the VRAM experts once the hot set is made
            // (below). The routed experts' sums join at the next layer's step 1.
            let ffn_norm = weights(&["hc_ffn_norm.weight"], gguf::F32)?;
            let (down, up) = (weights(&["hc_ffn_down_inject.weight"], ffn_down_t)?, weights(&["hc_ffn_up.weight"], ffn_up_t)?);
            let (gu_t, down_t) = (packing_of(l, "ffn_gate_shexp.weight").unwrap(), packing_of(l, "ffn_down_shexp.weight").unwrap());
            let (shared_gu, shared_down) = (weights(&["ffn_gate_shexp.weight", "ffn_up_shexp.weight"], gu_t)?, weights(&["ffn_down_shexp.weight"], down_t)?);
            let (router, halved) = load_halved(&g, &mut file, &gpu, &["ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"].map(|s| format!("blk.{l}.{s}")))?;
            let route = route[halved as usize];
            let turned = !mixer_turns.is_empty() && ffn_down_t == gguf::Q8_0;
            let back = [&x, &y, &w_attn, &ffn_norm, &n];
            let written = job2(after_mixer, &back, [streams_; 2], Per::Y);
            let second = rest.len(); // where the second mixer's jobs begin
            rest.push(if turned { but_turns(written) } else { written });
            if fetches() {
                rest.push(fetch_job(fetch, &router, usize::MAX));
            }
            let product = prod(ffn_down, &down, &n, &c);
            match turned {
                true => rest.extend(std::iter::once(but_turns(product)).chain(in_turns(2, &back, &down))),
                false => rest.push(product),
            }
            match ffn_up_k {
                None => {
                    let long = *ffn_checked.get_or_insert_with(|| both(two, |i| fused_same([None, up_iq4[i].mma], ffn_long[i], &up)));
                    rest.extend(twice(&|i| {
                        let three = vec![job(lowrank, &[&c, &a, &w_ffn], threads(low + inject), Per::Y).long(), prod_one(&params, up_iq4[i], &up, &a, &g_up).long(), job(combine, &[&n, &g_up, &hm], threads(d), Per::Y).long()];
                        with_long(three, long[i], (up_iq4[i].mma.is_some(), fast_of(up_iq4[i].half, up_iq4[i].near).is_some()), &up, &hm)
                    }));
                    rest.push(mixed(&params, fused_ffn, &up, &w_ffn, &hm));
                }
                Some((_, p)) => {
                    let long = *ffn_checked.get_or_insert_with(|| both(two, |i| fused_same(k_kernels(&p[i]), ffn_long[i], &up)));
                    rest.extend(twice(&|i| {
                        let three = [job(lowrank, &[&c, &a, &w_ffn], threads(low + inject), Per::Y), kjob_one(p[i], &up, &a, &g_up), job(combine, &[&n, &g_up, &hm], threads(d), Per::Y)];
                        let jobs = match &ffn_mixed[i] {
                            None => three.into(),
                            Some(runs) => three.into_iter().map(|j| j.but(runs)).chain([mixed_k(&params, runs, &up, &w_ffn, &hm)]).collect(),
                        };
                        with_long(jobs, long[i], (p[i].mma.is_some(), fast_of(p[i].half, p[i].near).is_some()), &up, &hm)
                    }))
                }
            }
            if let (Some(kernels), Some(backs), true) = (mixers16[1], backs16, rounding.get() && mixer_turns.is_empty()) {
                let jobs = rest.split_off(second);
                rest.extend(jobs.into_iter().map(|j| if j.kernel == fetch { j } else { j.not_for(past, usize::MAX) }));
                rest.extend(mixer16(backs[2], &back, kernels, [&down, &up], &w_ffn, &hm, &in16.as_ref().expect("rows in 16 bits").2[1]));
                made.push(hm.clone());
            }
            if let (Some((_, halve, ..)), Some(x16), true) = (rounded_parts.as_ref().filter(|p| p.0[l].is_some()), &experts16, rounding.get()) {
                rest.push(job(halve[looked(l, 0) as usize], &[&params, &hm, &x16[0]], [1, 1, 1], Per::PastBy(past, 1, 0)));
            }
            match route16.filter(|_| made.contains(&hm)) {
                Some(kernels) => {
                    let (kernel, grid) = kernels[halved as usize];
                    let on = bind(kernel, &[&params, &router, &in16.as_ref().expect("rows in 16 bits").2[1], &route_out]);
                    rest.push(Job { kernel, bind: on.clone(), grid: [1, 0, 0], per: Per::X, bytes: router.size(), batch: Some(vec![(past, kernel, on.clone(), [1, 0, 0]), (usize::MAX, kernel, on, grid)]), alt: None });
                    rest.push(prod(route, &router, &hm, &route_out).not_for(past, usize::MAX));
                }
                None => rest.push(prod(route, &router, &hm, &route_out)),
            }
            // The shared expert runs behind the picks, with the VRAM experts: the picks are all
            // the CPU waits for, and its experts (and their reads) are the longer way round.
            let mut shared = in_halves(vec![fixed(&shared_in_by, gu_t, &shared_gu, &hm, &gu)], &mut made);
            let activation_at = shared.len();
            match down_t {
                gguf::Q8_0 => shared.extend(twice(&|i| {
                    let (activation, down_out) = (job(swiglu, &[&gu, &act], threads(ff), Per::Y), prod_one(&params, shared_out[i], &shared_down, &act, &fsh));
                    match &shared_glu[i] {
                        None => vec![activation, down_out],
                        Some(runs) => vec![activation.but(runs), down_out.but(runs), fused_job(runs, &shared_down, &|kernel| bind(kernel, &[&params, &shared_down, &gu, &fsh]))],
                    }
                })),
                // In a K-quant, the activation and the product apart for every run: the kernel of the two in one is Q8_0's.
                _ => shared.extend([job(swiglu, &[&gu, &act], threads(ff), Per::Y), fixed(&shared_out_by, down_t, &shared_down, &act, &fsh)]),
            }
            if fetches() && fetch_input {
                mixer.push(fetch_job(fetch_in, &input_w, FETCH_IN));
            }
            let sent = send.zip(long_x.as_ref()).map(|(send, lx)| job(send, &[&params, &hm, &lx.host[0].0], [super::batch::send_groups(false), 1, 1], Per::None));
            layer.push(Layer { mixer, rest, vram: shared, shared: activation_at, guess: vec![], send: sent.into_iter().collect(), hand: None });
            read.extend([down, up, router.clone()]);
            reads.push(read);
            routers.push((route, router));
        }
        // KEYHOLE_WARM=MIB: so much of a layer's weights at most, 0 none; `card` or any other word, as much as the card's
        // cache is worth (`WarmUp`); unset, none with the head, whose checking runs then go in halves (`Split`).
        let warm_up = match std::env::var("KEYHOLE_WARM").ok() {
            None if draft > 0 => None,
            asked => WarmUp::new(&gpu, &reads, asked.and_then(|v| v.parse().ok()), &routed, &params, used),
        };
        drop(reads);
        if let Some((dir, _)) = &lean {
            if lighter == 0 {
                return Err(io::Error::other(format!("KEYHOLE_IQ4: {} holds no copy of a layer's attn_qkv_gate or attn_q", dir.display())));
            }
            println!("KEYHOLE_IQ4: attn_qkv_gate or attn_q in IQ4_NL in {lighter} of {layers} layers, from {}", dir.display());
        }
        let guess = rows_of(experts + 1);
        assert_eq!(made_rows.get(), widths.len(), "a row of the batch's is given a width and not made");
        for l in 1..layers {
            layer[l - 1].guess.push(prod(routers[l].0, &routers[l].1, &hm, &guess));
        }

        // Section 4.3: the last MoE's write-back, the output mixer (no inject rows), the output
        // matrix, for one position: its rows of the run's buffers are copied to `last` first.
        let mut global = |name: &str, typ| load(&g, &mut file, &gpu, &[name.to_string()], typ);
        let (out_norm, down, up) = (global("output_hc_norm.weight", gguf::F32)?, global("output_hc_down.weight", out_down_t)?, global("output_hc_up.weight", out_up_t)?);
        let w_output = global("output.weight", logits_k.map_or(gguf::Q8_0, |(kind, _)| kind.typ()))?;
        rounding.set(false); // the output's products are of the positions that write
        let logits_job = |x: &Buffer, y: &Buffer| logits_k.map_or_else(|| prod(logits, &w_output, x, y), |(_, p)| kjob(p, &w_output, x, y)); // of unsloth's files in a K-quant
        if let Some(lora) = &g.lora {
            println!("{}", lora.said()?); // every tensor is read: each the adapter names must have been merged
        }
        let [x1, fsh1, route1, moe1, cpu1, w1] = [0, 1, 2, 3, 4, 5].map(|i| &last[i].1);
        // The logits a pick needs (few.rs): after the output's product, each position's threshold
        // and the rows at it or above, into RAM (`Few::at`), for one position (`one`) or a run's.
        const { assert!(SHORT <= 16, "k::few_out has sixteen words for the positions' counts") };
        let few_buffers = few_kernels.map(|kernels| {
            let [ask, one] = [0; 2].map(|_| gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST));
            gpu.load(&ask, 0, &[0; 16]); // every row whole until a caller asks for fewer (few.rs `few_for`)
            gpu.load(&one, 0, &k::pos(0, 1));
            let (state, list) = (floats(SHORT * k::FEW_STATE), floats(SHORT * k::FEW_MOST));
            let into = gpu.host_storage(((16 + SHORT * k::FEW_MOST * 2 + SHORT * vocab) * 4) as u64, true);
            (kernels, ask, one, state, list, into)
        });
        let few_jobs = |single: bool, y: &Buffer| -> Vec<Job> {
            let Some(([prep, max, hist, threshold, pick, out], ask, one, state, list, (into, _))) = &few_buffers else { return vec![] };
            let pos = if single { one } else { &params };
            let rows = [vocab.div_ceil(256) as u32, 1, 1];
            vec![
                job(*prep, &[pos, state], [SHORT as u32, 1, 1], Per::None),
                job(*max, &[pos, y, state, ask], rows, Per::None),
                job(*hist, &[pos, y, state, ask], rows, Per::None),
                job(*threshold, &[pos, state, ask], [SHORT as u32, 1, 1], Per::None),
                job(*pick, &[pos, y, state, ask, list], rows, Per::None),
                job(*out, &[pos, y, state, list, into], [k::FEW_GROUPS, SHORT as u32, 1], Per::None),
            ]
        };
        let mut output = vec![
            job2(after_moe, &[x1, fsh1, route1, moe1, cpu1, w1, &out_norm, &n], [streams_; 2], Per::Y),
            prod(out_down, &down, &n, &c),
            mixed(&params, fused_out, &up, &w_attn, &h_out), // one position: no inject rows, so w_attn is not written
            logits_job(&h_out, &logits_buffer),
        ];
        output.extend(few_jobs(true, &logits_buffer));
        // The same for every position of a short run (`step_inner`), on the run's own rows: the
        // write-back then leaves in x each position's residual after the last layer.
        let short = longest_run.min(max);
        let logits_all = floats(short * vocab);
        let mut output_all = vec![
            job2(after_moe, &[&x, &fsh, &route_out, &moe_gpu, &cpu_in, &w_ffn, &out_norm, &n], [streams_; 2], Per::Y),
            prod(out_down, &down, &n, &c),
            mixed(&params, fused_out, &up, &w_attn, &h), // SHORT positions at most
            logits_job(&h, &logits_all),
        ];
        output_all.extend(few_jobs(false, &logits_all));
        let few = few_buffers.map(|(_, ask, _, _, _, (into, at))| few::Few::new(ask, into, at as *const u32));
        // The head (results/drafting.md section 3), on the layers' buffers: a layer of the same
        // kernels, its input and its output mixer its own. All of it is in VRAM before the hot
        // set is sized, which so gets what the head leaves.
        // KEYHOLE_HEAD_ROOM=1 (`Qwen4::head_room`): the head's keys and values are homes of experts too, so with a
        // copy engine they are made where its copies reach them, as the shared buffers are (`Gpu::vram_raw`).
        let head_room_asked = std::env::var_os("KEYHOLE_HEAD_ROOM").is_some_and(|v| v == "1");
        let mut head_raw: Option<[vk::Buffer; 2]> = None;
        let mut head = match (head, head_kernels) {
            (Some((path, _, _)), Some((products, [input, experts_in, experts_out], (top10, look), fused, best, next, head_glu))) => {
                let [eh, down, up, out_down, attn_in, attn_out, shared_in, shared_out, logits] = products;
                let hg = head_file.expect("the head's file read with the model's");
                let mut file = File::open(path)?;
                let l = hg.ints.get(&key("block_count")).map_or(0, |&n| n as usize).saturating_sub(1);
                let name = |s: &str| format!("blk.{l}.{s}");
                let mut weights = |list: &[&str], typ| load(&hg, &mut file, &gpu, &list.iter().map(|s| name(s)).collect::<Vec<_>>(), typ);
                // Written by the CPU, and by k::HEAD_NEXT between the steps of a chain (`draft::Chain`).
                let [run, fan] = [0; 2].map(|_| gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::STORAGE | BufferUsages::COPY_DST));
                let on = |p: Two<Product>, w: &Buffer, x: &Buffer, y: &Buffer| prod_on(&run, p, w, x, y);
                let (last, none, ones) = (floats(dd), floats(d), gpu.weights(bytes(&vec![1f32; max * streams])));
                // The mixers, the attention with its cache, the shared expert, the output mixer: the layers' kernels on its packing.
                let norms = weights(&["nextn.enorm.weight", "nextn.hnorm.weight"], gguf::F32)?;
                let (attn_norm, ffn_norm, out_norm) = (weights(&["hc_attn_norm.weight"], gguf::F32)?, weights(&["hc_ffn_norm.weight"], gguf::F32)?, weights(&["nextn.hc_head_norm.weight"], gguf::F32)?);
                let (attn_down, attn_up) = (weights(&["hc_attn_down_inject.weight"], head_typ)?, weights(&["hc_attn_up.weight"], head_typ)?);
                let (ffn_down, ffn_up) = (weights(&["hc_ffn_down_inject.weight"], head_typ)?, weights(&["hc_ffn_up.weight"], head_typ)?);
                let (out_down_w, out_up) = (weights(&["nextn.hc_head_down.weight"], head_typ)?, weights(&["nextn.hc_head_up.weight"], head_typ)?);
                let (w_in, w_out) = (weights(&["attn_q.weight", "attn_k.weight", "attn_v.weight"], head_typ)?, weights(&["attn_output.weight"], head_typ)?);
                let (q_norm, k_norm) = (weights(&["attn_q_norm.weight"], gguf::F32)?, weights(&["attn_k_norm.weight"], gguf::F32)?);
                let idx_w = weights(&["indexer.q_proj.weight", "indexer.k_proj.weight"], gguf::BF16)?;
                let (idx_qnorm, idx_knorm) = (weights(&["indexer.q_norm.weight"], gguf::F32)?, weights(&["indexer.k_norm.weight"], gguf::F32)?);
                let (shared_gu, shared_down) = (weights(&["ffn_gate_shexp.weight", "ffn_up_shexp.weight"], head_typ)?, weights(&["ffn_down_shexp.weight"], head_typ)?);
                let (router, halved) = load_halved(&hg, &mut file, &gpu, &[name("ffn_gate_inp.weight"), name("ffn_gate_inp_shexp.weight")])?;
                let mut head_out = None; // the whole output matrix as stored, kept where the list grows (`draft::Seen`)
                let w_logits = match &head_list {
                    None => load(&hg, &mut file, &gpu, &["output.weight".to_string()], head_typ)?,
                    // The list's rows, in its order, laid out as `load` lays out a whole matrix.
                    Some(list) => {
                        let (all, rows) = listed.take().expect("read with the list");
                        let mut packed = vec![0; rows.len()];
                        kernels::split(&rows, &mut packed, 2, if head_q8 { 32 } else { 16 });
                        println!("  the head's drafts over a list of {} of the {vocab} tokens (KEYHOLE_HEAD_LIST): its output matrix {:.1} MB for {:.1}", list.len(), rows.len() as f64 / 1e6, all.len() as f64 / 1e6);
                        if head_seen > 0 {
                            println!("  and over up to {head_seen} tokens more, those the context holds (KEYHOLE_HEAD_SEEN)");
                            head_out = Some(all);
                        }
                        gpu.weights(&packed)
                    }
                };
                // eh_proj's two halves, each a matrix of its own: W_eh [ê ; Ĥ_s] = W_e ê + W_h Ĥ_s, and
                // the embedding's half is the same for the four streams.
                let stored = hg.bytes(&mut file, &name("nextn.eh_proj.weight"), head_typ)?;
                let body = if head_q8 { 32 } else { 16 }; // bytes of a block's codes
                let side = d / 32 * (2 + body); // bytes of half a row
                let [eh_e, eh_h] = [0, side].map(|from| {
                    let rows: Vec<u8> = stored.chunks_exact(2 * side).flat_map(|row| &row[from..from + side]).copied().collect();
                    let mut packed = vec![0; rows.len()];
                    kernels::split(&rows, &mut packed, 2, body);
                    gpu.weights(&packed)
                });
                let (cache_k, cache_v) = match head_room_asked && gpu.dma.is_some() {
                    true => {
                        let made = || gpu.vram_raw(kv_floats as u64 * 4).expect("VRAM for the head's keys and values");
                        let ((k, k_raw, _), (v, v_raw, _)) = (made(), made());
                        head_raw = Some([k_raw, v_raw]);
                        (k, v)
                    }
                    false => (floats(kv_floats), floats(kv_floats)),
                };
                let (raw, pooled) = (floats(head_ring * 128), floats(ctx.div_ceil(4) * 128));
                // Its experts, all of them in VRAM, each packed as `pack` packs one: its router picks
                // among them all, and the CPU has no part in the head.
                let matrix = hg.stored(&name("ffn_gate_exps.weight"), head_typ)?.bytes() / experts; // its own (Q4_0 or Q8_0), whatever the model's experts are
                assert!((experts * 3 * matrix) as u64 <= gpu.device.limits().max_storage_buffer_binding_size as u64, "the head's experts do not fit one binding");
                let hot = gpu.storage((experts * 3 * matrix) as u64);
                let mut parts = [0u64; 3];
                for (at, part) in parts.iter_mut().zip(["gate", "up", "down"]) {
                    *at = hg.stored(&name(&format!("ffn_{part}_exps.weight")), head_typ)?.offset;
                }
                let (mut stored, mut packed) = (vec![0u8; 16 * matrix], vec![0u8; 16 * 3 * matrix]);
                for from in (0..experts).step_by(16) {
                    let count = 16.min(experts - from);
                    for (part, at) in parts.iter().enumerate() {
                        file.seek(SeekFrom::Start(at + (from * matrix) as u64))?;
                        file.read_exact(&mut stored[..count * matrix])?;
                        for (i, one) in stored[..count * matrix].chunks_exact(matrix).enumerate() {
                            kernels::split(one, &mut packed[(3 * i + part) * matrix..][..matrix], 2, body);
                        }
                    }
                    gpu.load(&hot, (from * 3 * matrix) as u64, &packed[..count * 3 * matrix]);
                }
                let slots = gpu.weights(&slot_bytes(&(0..experts as u32).collect::<Vec<u32>>()));
                let (mask, rule) = (gpu.weights(&[0xff; MASK as usize]), gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST)); // every expert, and exact's rule
                let first = vec![job(input, &[&run, &ple_in, &x, &last, &norms, &h, &n], [5, 1, 1], Per::Y), on(eh, &eh_e, &h, &y)];
                let fanned = vec![prod_on(&fan, eh, &eh_h, &n, &x)];
                let cache = vec![
                    job2(after_mixer, &[&x, &y, &ones, &attn_norm, &n], [streams_; 2], Per::Y), // x_s = W_h Ĥ_s + W_e ê
                    on(down, &attn_down, &n, &c),
                    job(lowrank, &[&c, &a, &w_attn], threads(low + inject), Per::Y).long(),
                    on(up, &attn_up, &a, &g_up).long(),
                    job(combine, &[&n, &g_up, &h], threads(d), Per::Y).long(),
                    mixed(&run, fused[0], &attn_up, &w_attn, &h),
                    on(attn_in, &w_in, &h, &qkv),
                    job(prep, &[&run, &qkv, &q_norm, &k_norm, &rope, &q, &cache_k, &cache_v], [(heads + 2 * kv) as u32, 1, 1], Per::Y),
                    on(idx_in, &idx_w, &h, &iqk),
                    job(head_idx_prep, &[&run, &iqk, &idx_qnorm, &rope, &iq, &raw], [5, 1, 1], Per::Y),
                    job(head_idx_pool, &[&run, &raw, &idx_knorm, &rope, &pooled], [1, 1, 1], Per::X),
                ];
                let mut rest = vec![
                    job(idx_scores, &[&run, &iq, &pooled, &scores], [(score_row / k::IDX_TILE) as u32, 1, 1], Per::Y),
                    job(idx_select, &[&run, &scores, &chosen], [1, 1, 1], Per::X),
                    job2(attend_scores, &[&run, &q, &cache_k, &chosen, &att_scores], score_groups, Per::Short),
                    match by_class {
                        true => job2(attend_class, &[&run, &cache_v, &chosen, &att_scores, &att_parts, &att_sums], class_groups, Per::Y),
                        false => job(attend, &[&run, &q, &cache_k, &cache_v, &qkv, &att, &chosen, &att_scores], [heads as u32, 1, 1], Per::Y),
                    },
                    on(attn_out, &w_out, &att, &y),
                    job2(after_mixer, &[&x, &y, &w_attn, &ffn_norm, &n], [streams_; 2], Per::Y),
                    on(down, &ffn_down, &n, &c),
                    mixed(&run, fused[0], &ffn_up, &w_ffn, &hm), // `rest` runs for a draft step alone: one position
                    on(route[halved as usize], &router, &hm, &route_out),
                    job(pick, &[&route_out, &picked, &slots, &routed, &mask, &rule], [1, 1, 1], Per::X),
                    on(shared_in, &shared_gu, &hm, &gu),
                ];
                // The activation and the down product, or with a shape of them both in one, in the place of the two.
                rest.extend(twice(&|i| match &head_glu[i] {
                    None => vec![job(swiglu, &[&gu, &act], threads(ff), Per::Y), prod_on(&run, [shared_out[i]; 2], &shared_down, &act, &fsh)],
                    Some(runs) => vec![fused_job(runs, &shared_down, &|kernel| bind(kernel, &[&run, &shared_down, &gu, &fsh]))],
                }));
                rest.extend([
                    job(experts_in, &[&routed, &hot, &hm, &act_experts], [(ff / kernels::NL_ROWS) as u32, used as u32, 1], Per::Z),
                    job(experts_out, &[&routed, &hot, &act_experts, &moe_gpu], [(d / kernels::NL_ROWS) as u32, 1, 1], Per::Y),
                    // Its residual, left in x; then the logits through its own output mixer.
                    job2(after_moe, &[&x, &fsh, &route_out, &moe_gpu, &none, &w_ffn, &out_norm, &n], [streams_; 2], Per::Y),
                    on(out_down, &out_down_w, &n, &c),
                    mixed(&run, fused[1], &out_up, &w_attn, &h_out),
                ]);
                rest.extend(looks.is_none().then(|| on(logits, &w_logits, &h_out, &logits_buffer)));
                let rest = match by_class {
                    true => {
                        let mut rest = rest;
                        let at = rest.iter().position(|j| j.kernel == attend_class[0]).expect("the head's attention by class");
                        rest.insert(at + 1, job(attend_join, &[&att_parts, &att_sums, &qkv, &att], [heads as u32, 1, 1], Per::Y));
                        rest
                    }
                    false => rest,
                };
                // Its ten most likely on the GPU, into RAM that the CPU reads once an event says the
                // step's kernels are done (`Head::top_host`). KEYHOLE_HEAD_TOP=0: the CPU finds them
                // in the logits, 620 KB read back and scanned a draft step, as before; =map: the
                // GPU's ten, read back through wgpu's mapping.
                let parts = k::top10().1;
                let (mut rest, top, top_host) = match std::env::var("KEYHOLE_HEAD_TOP").unwrap_or_default().as_str() {
                    "0" => (rest, None, None),
                    "map" => (rest, Some(floats(20)), None),
                    _ => {
                        let (top, at) = gpu.host_storage(80, true);
                        (rest, Some(top), Some((at as *const u8, gpu.event())))
                    }
                };
                let mut seen_count = None; // where the ten's kernel reads the list's length (k::top10_live)
                if let Some(top) = &top {
                    let tens = floats(parts * 20 + (head_seen > 0) as usize);
                    if let (true, Some(list)) = (head_seen > 0, &head_list) {
                        gpu.queue.write_buffer(&tens, parts as u64 * 80, &(list.len() as u32).to_le_bytes());
                        seen_count = Some((tens.clone(), parts as u64 * 80));
                    }
                    match (&looks, look) {
                        (Some(looks), Some((along, kernel))) => {
                            let z = floats(k::LOOK_DIRS + 4);
                            rest.push(job(along, &[&run, &looks.along, &h_out, &z], [1, 256, (k::LOOK_DIRS + 1).div_ceil(256) as u32], Per::None));
                            rest.push(job(kernel, &[&z, &looks.rows, &w_logits, &h_out, &tens, &looks.length], [k::LOOK_GROUPS as u32, 1, 1], Per::None));
                            seen_count = seen_count.map(|_| (looks.length.clone(), 0));
                        }
                        _ => rest.push(job(top10[0], &[&logits_buffer, &tens, top], [parts as u32, 1, 1], Per::None)),
                    }
                    rest.push(job(top10[1], &[&logits_buffer, &tens, top], [1, 1, 1], Per::None));
                }
                // The next pass's first draft step behind a pass's output, on a guess (`Guessing`),
                // where the ten come into RAM under an event: k::BEST on either logits' buffer, a
                // row a position, and k::COPY_ROW from the saved residuals.
                let saved = floats(short * dd);
                let guessing = (top_host.is_some() && draft::guessing()).then(|| {
                    let ([first_round, second_round], copy_row) = best;
                    let (part, row) = (floats(short * 2 * k::best().1), floats(4));
                    let ((found, found_at), (given, given_at)) = (gpu.host_storage(short as u64 * 8, true), gpu.host(draft::GIVEN as u64 + d as u64 * 4, false));
                    let rounds = |logits: &Buffer| [job(first_round, &[logits, &part, &found], [k::best().1 as u32, 1, 1], Per::Y), job(second_round, &[logits, &part, &found], [1, 1, 1], Per::Y)];
                    let last_row = job(copy_row, &[&saved, &row, &last], [(dd as u32).div_ceil(256), 1, 1], Per::None);
                    draft::Guessing { jobs: [rounds(&logits_buffer), rounds(&logits_all)], last_row, row, found: found_at as *const u32, given, given_at, caught: gpu.host((draft::CAUGHT + short * d * 4) as u64, false), events: [gpu.event(), gpu.event(), gpu.event()] }
                });
                let table = hg.bytes(&mut file, "token_embd.weight", head_typ)?;
                // The next pass's further draft steps run on the GPU behind its first (`draft::Chain`),
                // where the head drafts over a list: the list's rows of the head's embedding by place,
                // in RAM that k::HEAD_NEXT reads (75.5 MB for Qwen4-35B-A3B's list of 65,569 tokens,
                // none of VRAM), the chain's words in RAM, and a draft step's workgroups.
                let mut seen_rows = None; // the chain's rows in RAM, where the list grows
                let chain = match (&guessing, &head_list, &top) {
                    (Some(_), Some(list), Some(top)) if draft::chaining() => {
                        let row = d / 32 * if head_q8 { 34 } else { 18 };
                        let (rows, at) = gpu.host_storage((head_rows * row) as u64, false);
                        seen_rows = Some(at);
                        for (i, &t) in list.iter().enumerate() {
                            // Safety: the buffer's mapped bytes, row i of the list's; no GPU work reads it yet.
                            unsafe { std::ptr::copy_nonoverlapping(table[t as usize * row..][..row].as_ptr(), at.add(i * row), row) };
                        }
                        let calls = draft::step_calls([&first, &fanned, &cache, &rest]);
                        let groups: Vec<u32> = calls.iter().flat_map(|call| call.2).collect();
                        let args = gpu.buffer(groups.len() as u64 * 4, BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_SRC | BufferUsages::COPY_DST);
                        let ((words, words_at), state, (halt, halt_at)) = (gpu.host_storage(k::CHAIN_WORDS as u64 * 4, true), floats(4), gpu.host_word(256));
                        let groups = gpu.weights(&groups.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>());
                        let next = job(next, &[top, &rows, &words, &state, &ple_in, &args, &groups, &run, &fan, &halt], [1, 1, 1], Per::None);
                        let calls: Vec<(usize, BindGroup)> = calls.into_iter().map(|(kernel, bind, _)| (kernel, bind)).collect();
                        let raw = raw_chain.then(|| gpu.reel(std::iter::once(crate::reel::Act::Sorted(calls.len())).chain(draft::chain_step(&calls, &args, &pipes)).collect())).flatten();
                        let clock = std::env::var_os("KEYHOLE_TIMES").is_some().then(|| gpu.stamps(draft::CHAIN_PLACES));
                        Some(draft::Chain { next, calls, args, state, at: words_at as *mut u32, halt: halt_at as *mut u32, events: (0..SHORT).map(|_| gpu.event()).collect(), sent: 0, ahead: vec![], raw, clock, took: Default::default() })
                    }
                    _ => None,
                };
                let seen = head_out.map(|out| {
                    let list = head_list.as_ref().expect("a list that grows");
                    let mut place = vec![NONE; vocab];
                    list.iter().enumerate().for_each(|(i, &t)| place[t as usize] = i as u32);
                    let body = if head_q8 { 32 } else { 16 };
                    draft::Seen { room: head_seen, place, out, logits: w_logits.clone(), rows: seen_rows, count: seen_count, blocks: d / 32, body, rows_most: head_rows, fixed: list.len(), added: 0, anew: 0 }
                });
                Some(Head { seen, table, q8: head_q8, params: run, fan, x: x.clone(), last, jobs: [first, fanned, cache, rest], state: [cache_k, cache_v, raw, pooled], top: top.map(|top| (top, gpu.staging(80))), top_host, list: head_list, ahead: None, saved, guessing, chain, looks })
            }
            _ => None,
        };
        drop(file); // before the experts are read: while it is open, every unbuffered read of the file is slower (store.rs)
        gpu.wait();

        // Which experts live in VRAM, and where: by the warm-up's plan (tiers::plan), but that they share
        // their buffers with the attention's keys and values. Each attention layer's keys are
        // one buffer and its values another, a position's from byte 0 on as the kernels file
        // them; the same buffer holds the VRAM experts of some MoE layers in slots of an expert
        // each, counted from byte 0 too, from slot `first` on: below it are the keys, at first
        // those of one batch; the rest of what a full context's keys take holds experts until
        // the context reaches it (`make_room`). The layers are dealt out by how many experts
        // they hold, the one with most beside the one with fewest, so that the buffers come out
        // alike and none is short of experts for the slots its keys leave free.
        // Without a budget from the driver, 8 GB of experts. The budget can be generous until
        // VRAM runs short and then shrink, so the buffers are made, the budget is read again,
        // and if they came within MARGIN of it they are made again for the budget that holds then.
        let one = store.expert_bytes();
        let keys = kv_floats as u64 * 4; // bytes of a layer's keys, and of its values, at the full context
        let shared = 2 * late.len(); // buffers
        assert!(shared > 0 && shared == 2 * z.attention, "a qwen4exp without an attention layer, or the slots by layer dealt for other buffers");
        let room_x = std::env::var("KEYHOLE_ROOM_X").ok().and_then(|x| x.parse().ok()).unwrap_or(1).max(1);
        let key_bytes = (keys / ctx as u64) as usize;
        // With KEYHOLE_KVRAM the keys take at most the cache's rows (`Qwen4::key_room`).
        let key_room = |positions: usize| kvram.as_ref().map_or(positions.min(ctx), |kv| positions.next_multiple_of(4).min(kv.cap()));
        let keys = key_room(ctx) as u64 * key_bytes as u64;
        // The keys' room at first is a batch's; lent, the rows' own part of one (LEND_FROM), and a
        // longer piece makes more (`make_room`).
        let first = reach(key_room((if block.is_some() { LEND_FROM } else { max }) * room_x), ctx, key_bytes, one);
        let mover = gpu.storage(one as u64); // an expert's room, to move one through (`make_room`)
        // What the driver would make at a session's first requests, made now, before the experts are
        // sized against the budget (`made_ahead`): the room for the kernels' registers put aside,
        // and command memory for wgpu's encoders.
        let jobs = layer.iter().flat_map(|l| l.mixer.iter().chain(&l.rest).chain(&l.vram)).chain(&output).chain(head.iter().flat_map(|h| h.jobs.iter().flatten()));
        // A short piece's gate and up by expert on the IQ4_NL and Q8_0 files, on buffers of its own: it puts 160 bytes a
        // thread aside, more than any job's kernel there.
        let in_by_expert_apart = kq_experts.is_none().then(|| {
            let buffers = [(); 5].map(|_| gpu.storage(256));
            (in_by_expert, gpu.bind(&pipes[in_by_expert], &buffers.each_ref()))
        });
        made_ahead(&gpu, &pipes, jobs.flat_map(|j| std::iter::once(j).chain(j.alt.as_deref())), in_by_expert_apart.as_slice()); // the second set's too (twin.rs)
        let before = gpu.vram();
        if let (Some((_, at_start)), Some((_, used)), true) = (vram, before, std::env::var_os("KEYHOLE_VRAM_WATCH").is_some()) {
            // What VRAM holds beside the experts and the keys and values, by part (`ledger`).
            let parts = ledger(&z, stored(&g, &experts_or_cpu), head_stored, (copies, held), ctx, max, lend_to > LEND_FROM, kv16, store.expert_bytes());
            let mb = |b: u64| b as f64 / 1e6;
            parts.iter().for_each(|(what, bytes)| println!("  VRAM beside the experts and the keys: {:.1} MB {what}", mb(*bytes)));
            let sum: u64 = parts.iter().map(|p| p.1).sum();
            println!("  VRAM beside the experts and the keys: {:.1} MB in all as reckoned; {:.1} MB taken since the load began, {:.1} before it", mb(sum), mb(used - at_start), mb(at_start));
        }
        if let (Some((_, used)), true) = (before, asked > LEND_FROM && std::env::var_os("KEYHOLE_TIMES").is_some()) {
            let gb = vram.map(|(budget, used)| format!("{:.2} GB of a budget of {:.2}", used as f64 / 1e9, budget as f64 / 1e9));
            println!("  VRAM beside the shared buffers: {:.3} GB, reckoned before the load {:.3} GB (`beside`; the file's tensors {weights} bytes, the head's {head_weights:?}); before the load {gb:?}", used as f64 / 1e9, reckoned as f64 / 1e9);
        }
        let mut room = before.map_or(8e9 + (shared as u64 * keys) as f64, |(budget, used)| budget as f64 - used as f64 - margin);
        let limit = gpu.device.limits().max_storage_buffer_binding_size as u64;
        // Lent, the rows' block is one more home, after the shared buffers, of whole layers whose
        // experts fit its holes (`lenders`): room that costs nothing beside the rows.
        let holes: &[u32] = block.as_ref().map_or(&[][..], |block| &block.3[..]);
        let (t_before, mut tries) = (t_open.elapsed().as_secs_f64(), 0);
        // What a try made and gave back has to count as free before the next: else that finds the room short by as much, and the one after it by what that
        // one made, down to half of the card's experts and less (issue #70).
        let settles = || before.iter().for_each(|(budget, used)| gpu.vram_settles(budget.saturating_sub(*used), "a try for the experts' buffers"));
        // With a copy engine, and where the CPU may write all of VRAM (Resizable BAR on,
        // `Gpu::bar_window`), the shared buffers are made mapped (`Gpu::vram_mapped`), so that a
        // pass's moves are packed straight into their slots and the engine copies only the ones that
        // leave (`Qwen4::moves_dma`): not with KEYHOLE_BAR=0, nor with the rows' block lent, whose
        // experts are on memory of its own. Without Resizable BAR the CPU writes only a window of
        // VRAM, which these buffers outgrow (each is as long as its keys at least): made there, they
        // found no room at any size, and the load ended.
        let window = gpu.bar_window();
        let whole = window > 0 && window >= gpu.vram_size();
        if gpu.dma.is_some() && window > 0 && !whole {
            println!("  Resizable BAR is off: the CPU writes {:.2} GB of the card's {:.2} GB of VRAM, so the experts' moves are copied there rather than packed straight into VRAM", window as f64 / 1e9, gpu.vram_size() as f64 / 1e9);
        }
        let mut bar = gpu.dma.is_some() && whole && block.is_none() && std::env::var_os("KEYHOLE_BAR").is_none_or(|v| v != "0");
        // KEYHOLE_HEAD_ROOM=1 (`Qwen4::head_room`): the head's keys and its values, each made for the whole
        // context at `key_bytes` a position as a layer's are (and so as many slots long as a full context's
        // keys), are two more homes, after the shared buffers: each of whole layers whose experts fit its
        // slots past the head's first batch, those with fewest experts first (`fewest`). Not where the slots differ
        // by layer (the shared buffers' dealing by size wants every layer of a size in their whole number),
        // with the rows lent, nor with the moves packed straight into VRAM, which these buffers are not.
        let head_room: Result<[Buffer; 2], &str> = match (&head, head_room_asked) {
            (_, false) => Err(""),
            (None, true) => Err("there is no drafting head"),
            _ if ones.iter().any(|&own| own != one) => Err("this file's experts differ in size by layer"),
            _ if block.is_some() => Err("the batch's rows are lent (KEYHOLE_LEND)"),
            _ if bar => Err("the moves are packed straight into VRAM (KEYHOLE_BAR)"),
            (Some(h), true) => Ok([h.state[0].clone(), h.state[1].clone()]),
        };
        let head_first = reach(head_reach(max * room_x), ctx, key_bytes, one);
        let head_slots = head_room.as_ref().map_or(0, |[k, _]| (k.size() / one as u64) as usize);
        let head_holes = head_slots.saturating_sub(head_first); // each buffer's, at the load
        let mut kept_out; // whether one binding's length keeps experts out of VRAM that it had room for (`too_many`)
        let (hot, recent, slot, home, held, shared_buffers, shared_raw, shared_at, shared_memories) = loop {
            (tries, kept_out) = (tries + 1, false);
            // As many experts as fit with the keys: a buffer is as long as its keys at least, and
            // has `first` slots and `spare` more below its experts' count.
            // Of slots by layer (`ones`), each buffer's own size, and its first slot past the keys (`below`).
            let size = |held: usize, spare: usize, own: usize| keys.max((below(first, one, own) + spare + held) as u64 * own as u64);
            // The buffers are as long as their keys whatever the budget says. Where it has not
            // even that much room, the experts still get the places the keys have not reached,
            // which cost nothing (reckoned against the room alone, no number of experts fitted
            // and VRAM held none: 0 for 3,816 free places at 216,000 positions). --vram-gb counts
            // experts of the largest size (`one`) whatever their slots, so that a pinned hot set is
            // the same experts with slots by layer or without.
            let fits = room.max((shared as u64 * keys) as f64);
            let least = ones.iter().copied().min().unwrap_or(one);
            let mut n = ((vram_bytes.max(0.0) / one as f64) as usize).min(((fits + ((holes.len() + 2 * head_holes) * one) as f64).max(0.0) / least as f64) as usize);
            let (hot, recent, home, held, own, firsts) = loop {
                let (hot, recent) = plan(warm, n);
                let held: Vec<usize> = hot.chunks(experts).map(|layer| layer.iter().filter(|&&h| h).count()).collect();
                let lent = lenders(&held, holes.len());
                // The head's keys' buffer, then its values', each the home of the layers whose experts fit
                // its slots past the head's first batch, those with fewest first (`fewest`), of those not taken before.
                let (to_k, to_v) = match head_room.is_ok() {
                    true => {
                        let to_k = fewest(&held, head_holes);
                        let rest: Vec<usize> = held.iter().zip(&to_k).map(|(&h, &k)| if k { 0 } else { h }).collect();
                        let to_v = fewest(&rest, head_holes);
                        (to_k, to_v)
                    }
                    false => (vec![false; layers], vec![false; layers]),
                };
                let mut order: Vec<usize> = (0..layers).filter(|&l| !lent[l] && !to_k[l] && !to_v[l]).collect();
                order.sort_by_key(|&l| (held[l], l));
                let mut home = vec![shared; layers]; // [layer]: the buffer its experts are in (`shared`: the rows' block)
                if block.is_none() && ones.iter().any(|&own| own != one) {
                    deal_by_size(&order, &ones, &mut home, shared);
                } else if block.is_none() {
                    for (i, &l) in order.iter().enumerate() {
                        let i = i % (2 * shared);
                        home[l] = if i < shared { i } else { 2 * shared - 1 - i };
                    }
                } else {
                    deal_lent(&order, &held, &mut home[..], shared);
                }
                for l in (0..layers).filter(|&l| to_k[l] || to_v[l]) {
                    home[l] = shared + to_v[l] as usize; // the head's keys' buffer, or its values'
                }
                let homes = shared + block.is_some() as usize + 2 * head_room.is_ok() as usize;
                let held: Vec<usize> = (0..homes).map(|b| (0..layers).filter(|&l| home[l] == b).map(|l| held[l]).sum()).collect(); // [buffer]
                // [buffer]: its slots' bytes, those of its layers (`deal_by_size` gives each buffer layers of one size).
                let own: Vec<usize> = (0..shared).map(|b| (0..layers).filter(|&l| home[l] == b).map(|l| ones[l]).max().unwrap_or(one)).collect();
                assert!((0..layers).all(|l| home[l] >= shared || ones[l] == own[home[l]]), "a shared buffer with slots of two sizes");
                let firsts: Vec<usize> = own.iter().map(|&own| below(first, one, own)).collect();
                let over = held[..shared].iter().zip(&own).map(|(&held, &own)| size(held, 0, own)).sum::<u64>() as f64 - fits;
                let long = too_many(&held[..shared], &firsts, &own, limit);
                if (over <= 0.0 && long == 0) || n == 0 {
                    break (hot, recent, home, held, own, firsts);
                }
                kept_out = over <= 0.0;
                n -= ((over / one as f64).ceil() as usize).max(long).clamp(1, n);
            };
            // Room that is left, where --vram-gb asks for fewer experts than fit: slots for them
            // to move to when the keys come, as far as a full context's keys reach. So a hot
            // set that is pinned beside a full context's keys stays the same experts throughout.
            let most = own.iter().zip(&firsts).map(|(&own, &first)| below(reach(key_room(ctx), ctx, key_bytes, one), one, own).saturating_sub(first)).max().unwrap_or(0);
            let spare = spare_slots(&held[..shared], &firsts, most, keys, &own, fits, limit);
            let sizes: Vec<u64> = held[..shared].iter().zip(&own).map(|(&held, &own)| size(held, spare, own)).collect();
            let mut slot = vec![NONE; layers * experts];
            let (mut next, mut lent) = (firsts.iter().map(|&first| first as u32).collect::<Vec<u32>>(), holes.iter());
            let mut next_head = [head_first as u32; 2]; // the head's two buffers' (`head_room`)
            for (id, s) in slot.iter_mut().enumerate().filter(|(id, _)| hot[*id]) {
                match home[id / experts] {
                    b if b < shared => {
                        *s = next[b];
                        next[b] += 1;
                    }
                    b if head_room.is_ok() => {
                        *s = next_head[b - shared];
                        next_head[b - shared] += 1;
                    }
                    _ => *s = *lent.next().expect("a hole for every expert whose home is the rows' block"),
                }
            }
            assert!(next_head.iter().all(|&next| next as usize <= head_slots.max(head_first)), "more experts in one of the head's buffers than it has slots");
            assert!(sizes.iter().all(|&bytes| bytes <= limit), "the experts and keys of a buffer do not fit one binding");
            // In wgpu's memory, whatever their size: these are dropped below, and memory of a buffer's own would stay (Gpu::own).
            // With a copy engine, which the moves' copies run on (`Qwen4::moves_dma`), on memory of their own
            // made for both queues (`Gpu::vram_raw`), with their raw handles, given back below if they are made again;
            // mapped where the CPU packs the moves into them (`bar`). Memory of their own that the card has no room
            // for is refused (where wgpu's buffers are made past the budget): then, as past the budget, with less.
            let usage = BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC;
            let lo_raw = match std::env::var("KEYHOLE_LAYER_OUTER").ok().as_deref() {
                Some("0") => false,
                None | Some("1") => held.iter().sum::<usize>() + store.slots < layers * experts,
                Some(s) => s.parse::<usize>().is_ok_and(|t| t >= 2),
            };
            let raw_shared = gpu.dma.is_some() || lo_raw;
            let (mut buffers, mut handles, mut memories, mut at, mut short) = (vec![], vec![], vec![], vec![], false);
            for &bytes in &sizes {
                if !raw_shared {
                    buffers.push(gpu.buffer(bytes, usage));
                    continue;
                }
                let made = match bar {
                    true => gpu.vram_mapped(bytes).map(|(buffer, raw, memory, mapped)| (buffer, raw, memory, Some(mapped as usize))),
                    false => gpu.vram_raw(bytes).map(|(buffer, raw, memory)| (buffer, raw, memory, None)),
                };
                let Some((buffer, raw, memory, mapped)) = made else {
                    short = true;
                    break;
                };
                (buffers.push(buffer), handles.push(raw), memories.push(memory), at.push(mapped));
            }
            let unmade: u64 = sizes[memories.len().max(buffers.len())..].iter().sum();
            buffers.extend(block.as_ref().map(|block| block.4.clone()));
            handles.extend(block.as_ref().map(|block| block.5));
            if let Ok(pair) = &head_room {
                buffers.extend(pair.iter().cloned());
                handles.extend(head_raw.into_iter().flatten()); // with a copy engine: they are on memory of their own
            }
            // The VRAM the CPU writes refused at the first buffer, where the driver gives it as large
            // as VRAM: the same buffers in VRAM alone, as with KEYHOLE_BAR=0. A refusal after some
            // were made is VRAM short of room, which fewer experts answer below, still mapped: the
            // loads at a full VRAM take two or three tries, and the moves packed straight into VRAM
            // stay (results/writing.md, "The moves packed straight into VRAM").
            if short && bar && memories.is_empty() {
                println!("  the card refused {:.2} GB of the shared buffers in the VRAM the CPU writes: they are made in VRAM alone, and the experts' moves copied (as KEYHOLE_BAR=0)", unmade as f64 / 1e9);
                bar = false;
                drop(buffers);
                gpu.wait(); // frees them
                memories.into_iter().for_each(|memory| gpu.free(memory));
                settles();
                continue;
            }
            let over = match (before, gpu.vram()) {
                (Some((_, start)), Some((budget, used))) if used as f64 + margin > budget as f64 => Some(budget as f64 - start as f64 - margin),
                _ => None,
            };
            let less = if short { Some(over.unwrap_or(room).min(room - unmade as f64)) } else { over };
            match less {
                Some(less) if less < room && !(short && tries > 8) => {
                    room = less;
                    drop(buffers);
                    gpu.wait(); // frees them
                    memories.into_iter().for_each(|memory| gpu.free(memory));
                    settles();
                }
                _ if short => {
                    // The context's keys alone outgrow what VRAM has beside the model's other parts: say so,
                    // and how long a context's keys fit there.
                    let gb = |bytes: f64| bytes / 1e9;
                    let need = (shared as u64 * keys) as f64;
                    let (budget, left) = before.map_or((0.0, 0.0), |(budget, used)| (budget as f64, (budget as f64 - used as f64 - margin).max(0.0)));
                    let fits = (left / (need / key_room(ctx) as f64)) as usize / 16384 * 16384;
                    // An error, not a panic: the buffers made so far are given back first, as for a try with less.
                    drop(buffers);
                    gpu.wait();
                    memories.into_iter().for_each(|memory| gpu.free(memory));
                    return Err(io::Error::new(io::ErrorKind::OutOfMemory, format!("VRAM has no room for the context's keys and values: a context of {ctx} positions takes {:.2} GB of them, and VRAM has {:.2} GB for them: its budget of {:.2} GB less the model's other parts and {:.2} GB kept spare (the card refused {unmade} bytes of them after {tries} tries). Start with a shorter context: the keys of about {fits} positions fit", gb(need), gb(left), gb(budget), gb(margin))));
                }
                _ => break (hot, recent, slot, home, held, buffers, handles, at, memories),
            }
        };
        let t_made = t_open.elapsed().as_secs_f64();
        if kept_out {
            println!("  VRAM has room for more experts than the {} it holds: they lie in {shared} buffers, and this GPU binds {:.2} GB of one at most to a kernel", hot.iter().filter(|&&h| h).count(), limit as f64 / 1e9);
        }
        // Where VRAM holds every expert, RAM is for those that leave it as a full context's keys take their slots
        // (`make_room`; of the head's two buffers and the lent rows' block, every one may), with the room a batch's layer and
        // the next one's need beside them, and a pass's moves on their way (`late_on`). A layer may lose all that its buffer
        // does, and a piece keeps every layer an equal share of RAM (`settle`), so each has the room of the most one loses.
        // What --ram-gb gave past that would hold copies of VRAM's experts and is given back, before an expert enters RAM
        // (results/placement.md, "RAM where VRAM holds every expert").
        let (ram_slots, moved_room) = (store.slots, MOVED.max(MOVES[1] * copies));
        if hot.iter().all(|&h| h) {
            let full = reach(key_room(ctx), ctx, key_bytes, one);
            // [buffer]: how many of its experts leave.
            let leave: Vec<usize> = held.iter().enumerate().map(|(b, &held)| {
                let own = (0..layers).find(|&l| home[l] == b).map_or(one, |l| ones[l]);
                let slots = if b < shared { (shared_buffers[b].size() / own as u64) as usize } else { 0 };
                held - staying(held, slots, below(full, one, own))
            }).collect();
            store.shrink(layers * leave.iter().max().unwrap_or(&0) + 2 * experts + 2 * moved_room);
            if store.slots < ram_slots {
                let gb = |slots: usize| (slots * store.slot_bytes()).min(ram_bytes) as f64 / 1e9;
                println!("  RAM: VRAM holds every expert: {:.2} GB of the {:.2} for experts stay {}, room for {} ({} leave VRAM as the context fills; the rest for a batch's layers and the moves)", gb(store.slots), gb(ram_slots), if store.locked { "locked" } else { "taken" }, store.slots, leave.iter().sum::<usize>());
            }
        }
        let hot_buffers: Vec<Buffer> = home.iter().map(|&b| shared_buffers[b].clone()).collect();
        let hot_raw: Vec<vk::Buffer> = match gpu.dma.is_some() {
            true => home.iter().map(|&b| shared_raw[b]).collect(),
            false => vec![],
        };
        // Each layer's experts' buffer in the CPU's view, if every one is mapped (`moves::Copier::at`).
        let hot_at: Vec<usize> = home.iter().map(|&b| shared_at.get(b).copied().flatten()).collect::<Option<Vec<usize>>>().unwrap_or_default();
        // How often the warm-up used each expert (`make_room`).
        let mut warm_uses = vec![0u32; layers * experts];
        (0..warm.tokens).for_each(|t| (0..layers).for_each(|l| warm.ids(t, l).for_each(|id| warm_uses[id as usize] += 1)));
        // The attention's runs on its keys and values, at their places in each layer's `rest`: `prep`
        // where the layer's runs on the token mixer's output begin, the attention after the indexer.
        // With KEYHOLE_KVRAM the cache's runs follow the attention's, which they stand for once the
        // cache is in use (kvram.rs `rest`).
        for (a, (l, at_prep, at_attend, q_norm, k_norm, w_out)) in late.iter().enumerate() {
            let (cache_k, cache_v) = (&shared_buffers[2 * a], &shared_buffers[2 * a + 1]);
            let mut attention = vec![job2(attend_scores, &[&params, &q, cache_k, &chosen, &att_scores], score_groups, Per::Short)];
            match grouped && by_class {
                true => {
                    attention.push(job2(attend_class, &[&params, cache_v, &chosen, &att_scores, &att_parts, &att_sums], class_groups, Per::Short));
                    if fetches() {
                        attention.push(fetch_job(fetch_cls, w_out, FETCH_CLS));
                    }
                    attention.push(job(attend_join, &[&att_parts, &att_sums, &qkv, &att], [heads as u32, 1, 1], Per::Short));
                }
                false => {
                    attention.push(job(attend, &[&params, &q, cache_k, cache_v, &qkv, &att, &chosen, &att_scores], [heads as u32, 1, 1], if grouped { Per::Short } else { Per::Y }));
                    if fetches() {
                        attention.push(fetch_job(fetch_cls, w_out, FETCH_CLS));
                    }
                }
            }
            if grouped {
                attention.push(job(attend_group, &[&params, &q, cache_k, cache_v, &qkv, &att, &chosen], [kv as u32, 1, 1], Per::Long));
            }
            let prep_job = job(prep, &[&params, &qkv, q_norm, k_norm, &rope, &q, cache_k, cache_v], [(heads + 2 * kv) as u32, 1, 1], Per::Y);
            let cache = kvram.as_mut().map_or(vec![], |kv| {
                let at = super::kvram::At { a, prep: *at_prep, attend: *at_attend + 1, today: attention.len(), cache: attention.len() + 3 };
                let buffers = |bind: &BindGroup| bound.borrow().get(bind).expect("a job's buffers, kept by `bind`").clone();
                kv.jobs(&gpu, &pipes, &job, &buffers, *l, at, &params, &chosen, [cache_k, cache_v], &prep_job, &attention)
            });
            let rest = &mut layer[*l].rest;
            rest.splice(*at_attend..*at_attend, attention.into_iter().chain(cache));
            rest.insert(*at_prep, prep_job);
        }
        // Step 6's picks and the VRAM experts, now that each layer's buffer and slots exist.
        let slots: Vec<Buffer> = (0..layers).map(|l| gpu.weights(&slot_bytes(&slot[l * experts..][..experts]))).collect();
        for (l, jobs) in layer.iter_mut().enumerate() {
            // The router's picks, through the layer's part of the mask.
            let layer_mask = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &mask, offset: l as u64 * MASKS, size: wgpu::BufferSize::new(MASK) });
            let entries = [route_out.as_entire_binding(), picked.as_entire_binding(), slots[l].as_entire_binding(), routed.as_entire_binding(), layer_mask, rule.as_entire_binding()];
            let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[pick].get_bind_group_layout(0), entries: &entries });
            jobs.rest.push(Job { kernel: pick, bind, grid: [1, 1, 1], per: Per::X, bytes: 0, batch: None, alt: None });
            let (in_grid, in_per) = match k::positions_together() {
                true => ([used as u32, 1, (ff / kernels::NL_ROWS) as u32], Per::Y),
                false => ([(ff / kernels::NL_ROWS) as u32, used as u32, 1], Per::Z),
            };
            let [(k_in, in_grid), (k_out, out_grid)] = kq_experts.as_ref().map_or([(experts_in, in_grid), (experts_out, [(d / kernels::NL_ROWS) as u32, 1, 1])], |kx| kx.run[l]);
            // The second set's where it has other shapes of them (twin.rs).
            let [(a_in, a_in_grid), (a_out, a_out_grid)] = kq_run_alt.as_ref().map_or([(k_in, in_grid), (k_out, out_grid)], |run| run[l]);
            jobs.vram.push(job2([k_in, a_in], &[&routed, &hot_buffers[l], &hm, &act_experts], [in_grid, a_in_grid], in_per));
            jobs.vram.push(job2([k_out, a_out], &[&routed, &hot_buffers[l], &act_experts, &moe_gpu], [out_grid, a_out_grid], Per::Y));
        }
        // With the head, the second half-run of a pass's checking run (`Split`): every run of a
        // layer again, on the same buffers, each buffer of rows bound h rows on, for every first
        // half of h positions a pass can have; B's `Pos` for A's, and for the n-gram history the
        // one B's first position sees. Where the card cannot bind a buffer that far on, none for h.
        let split = (draft > 0).then(|| {
            let (b_params, full, b_hist) = (gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST), gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST | BufferUsages::COPY_SRC), floats(9 * dd));
            // The router's outputs and the picks, whose rows of 513 and 30 words this card (32
            // bytes) cannot bind from every row on: B's are in buffers of their own, from row 0.
            let (b_route, b_picked) = (floats(short * (experts + 1)), floats(short * 3 * used));
            let hist_job = job(ple_hist, &[&params, &b_hist, &ple_cs], threads(dd), Per::None);
            let align = gpu.device.limits().min_storage_buffer_offset_alignment as u64;
            let per: std::collections::HashMap<Buffer, u64> = row_bytes.borrow().iter().cloned().chain([(routed.clone(), 112)]).collect(); // routed: kernels::ROUTED, 112 bytes a position
            let bound = bound.borrow();
            let own = [(&params, &b_params), (&hist, &b_hist), (&route_out, &b_route), (&picked, &b_picked)];
            fn rows_on<'a>(per: &std::collections::HashMap<Buffer, u64>, b: &'a Buffer, h: u64) -> wgpu::BindingResource<'a> {
                match per.get(b) {
                    Some(&bytes) => wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: h * bytes, size: None }),
                    None => b.as_entire_binding(),
                }
            }
            let remap = |bind: &BindGroup, kernel: usize, h: u64| {
                let buffers = bound.get(bind).expect("every run of a layer binds buffers whose list is kept");
                let entries: Vec<_> = (buffers.iter().enumerate())
                    .map(|(i, b)| {
                        let resource = match own.iter().find(|(of, _)| *of == b) {
                            Some((_, b)) => b.as_entire_binding(),
                            None => rows_on(&per, b, h),
                        };
                        wgpu::BindGroupEntry { binding: i as u32, resource }
                    })
                    .collect();
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[kernel].get_bind_group_layout(0), entries: &entries })
            };
            // The rows B's runs bind h rows on: of every buffer of rows its runs bind but its own,
            // and of `routed`, which its picks bind with its own router outputs and picks.
            let shifted: Vec<u64> = (layer.iter().flat_map(|jobs| jobs.mixer.iter().chain(&jobs.rest).chain(&jobs.vram)))
                .flat_map(|j| bound.get(&j.bind).into_iter().flatten())
                .filter(|b| !own.iter().any(|(of, _)| of == b))
                .filter_map(|b| per.get(b).copied())
                .chain([112])
                .collect();
            let jobs: Vec<Option<Vec<[Vec<Job>; 3]>>> = (1..=draft as u64)
                .map(|h| {
                    shifted.iter().all(|&bytes| h * bytes % align == 0).then(|| {
                        (layer.iter().enumerate())
                            .map(|(l, jobs)| {
                                // Each job and its other self of a second set of shapes (twin.rs).
                                let half = |list: &[Job]| -> Vec<Job> {
                                    let one = |j: &Job| -> Job {
                                        {
                                            let bind = match j.kernel == pick {
                                                // The router's picks, through the layer's part of the mask, as above.
                                                true => {
                                                    let layer_mask = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &mask, offset: l as u64 * MASKS, size: wgpu::BufferSize::new(MASK) });
                                                    let entries = [b_route.as_entire_binding(), b_picked.as_entire_binding(), slots[l].as_entire_binding(), rows_on(&per, &routed, h), layer_mask, rule.as_entire_binding()];
                                                    let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
                                                    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[pick].get_bind_group_layout(0), entries: &entries })
                                                }
                                                false => remap(&j.bind, j.kernel, h),
                                            };
                                            // A half-run has SHORT positions at most: of the kernels by a run's length, those up to the first
                                            // that serves so many, which may be a batch's, or say that such a run has no workgroups.
                                            let batch = j.batch.as_ref().map(|many| {
                                                let most = many.iter().position(|m| m.0 >= SHORT).map_or(many.len(), |i| i + 1);
                                                many[..most].iter().map(|(most, kernel, bind, grid)| (*most, *kernel, remap(bind, *kernel, h), *grid)).collect()
                                            });
                                            Job { kernel: j.kernel, bind, grid: j.grid, per: j.per, bytes: j.bytes, batch, alt: None }
                                        }
                                    };
                                    list.iter().map(|j| one(j).or(j.alt.as_deref().map(one))).collect()
                                };
                                [half(&jobs.mixer), half(&jobs.rest), half(&jobs.vram)]
                            })
                            .collect()
                    })
                })
                .collect();
            let (half, by_share) = match std::env::var("KEYHOLE_HALVES").ok() {
                Some(v) if v == "share" => (Some(0), true),
                v => match v.map(|v| v.parse::<usize>().expect("KEYHOLE_HALVES takes a number of positions, or share")) {
                    Some(0) => (None, false),
                    Some(n) => (Some(n), false),
                    None => (Some(0), false),
                },
            };
            if std::env::var_os("KEYHOLE_TIMES").is_some() {
                let made: Vec<String> = (1..=draft).filter(|h| jobs[h - 1].is_some()).map(|h| h.to_string()).collect();
                let made = if made.is_empty() { "none".to_string() } else { made.join(", ") };
                println!("  a checking run in halves: made for a first half of {made} positions (the card binds a buffer from a multiple of {align} bytes on), {}", half.map_or("not used (KEYHOLE_HALVES=0)".to_string(), |n| if n == 0 { "the nearest to half of the run's".to_string() } else { format!("{n} positions") }) + &if by_share { format!(", while the CPU computes {:.0}% of the runs' picks or more (KEYHOLE_HALVES=share)", super::SHARE * 1e2) } else { String::new() });
            }
            Box::new(Split { jobs, params: b_params, full, history: hist.clone(), hist: b_hist, hist_job, route: (route_out.clone(), b_route), picked: b_picked, events: (0..layers).map(|_| [gpu.event(), gpu.event()]).collect(), half, by_share, last: None })
        });
        // A long batch's experts by expert. Between a layer's router and the next layer nothing
        // else uses the mixers' n, g_up and p, nor the VRAM experts' activations: the pairs'
        // outputs go to n (4 max pairs of d), their gates and activations to g_up, their ups to
        // act_experts (both hold more), and p is the scratch (at 1,354 positions 32 experts).
        let room = 4 * max;
        let (columns, xrow, take) = (floats(4 * room), floats(room), floats(max * used));
        let same = gpu.weights(&slot_bytes(&(0..room as u32).collect::<Vec<u32>>())); // a pair's activations are its own row
        // Gate and up's columns and down's, apart where theirs take other numbers of pairs (kquant_reads, kquant_many) in
        // either set of shapes; a set whose two take the same binds down to gate's and up's.
        let column = kq_experts.as_ref().map_or([k::TB; 2], |kx| kx.column);
        let column_alt = kq_alt.as_ref().map(|kx| kx.column);
        let columns_down = if column[0] == column[1] && column_alt.is_none_or(|c| c[0] == c[1]) { columns.clone() } else { floats(4 * room) };
        // Each layer's gate, up and down by expert: of K-quants by the layer's packings (quants.rs).
        let parts: Vec<[usize; 3]> = (0..layers).map(|l| kq_experts.as_ref().map_or([grouped_kernels[0], grouped_kernels[1], grouped_kernels[2]], |kx| kx.many[l])).collect();
        let by = |l: usize, i: usize| &pipes[parts[l][i]];
        let binds_of = |parts: &[[usize; 3]], column: [usize; 2], l: usize, w: &Buffer| {
            let down = if column[0] == column[1] { &columns } else { &columns_down };
            let by = |i: usize| &pipes[parts[l][i]];
            [gpu.bind(by(0), &[&columns, w, &hm, &g_up, &xrow]), gpu.bind(by(1), &[&columns, w, &hm, &act_experts, &xrow]), gpu.bind(by(2), &[down, w, &g_up, &n, &same])]
        };
        let on = |l: usize, w: &Buffer| binds_of(&parts, column, l, w);
        // The scratch's experts and the pairs a round holds: lent, while the holes hold experts,
        // what the rows' own part holds (`Lend`), and all of the rows once a long piece has them.
        let scratch = [(LEND_FROM * row * 4 / one, 4 * LEND_FROM), ((p.size() / one as u64) as usize, room)];
        let (slots_now, room_now) = scratch[block.is_none() as usize];
        // The indexer's scores as a scratch where the GPU lays experts out from RAM (`Grouped::big`):
        // of their rows the batch's own part only, which no expert is lent.
        let big_slots = max.min(LEND_FROM) * score_row * 4 / one;
        let short_in = kq_experts.is_none().then(|| (in_by_expert, hot_buffers.iter().map(|w| gpu.bind(&pipes[in_by_expert], &[&columns, w, &hm, &act_experts, &xrow])).collect()));
        // The scratch's way in from RAM: memory the queue copies from, and the copy engine (its raw handle).
        let from_hosts = [0, 1].map(|_| gpu.host_raw((p.size() / one as u64 * one as u64).max(256), true));
        // The second set's experts by expert where they are other kernels (twin.rs): their own bindings, swapped in with
        // the set, and a long piece's of its own. The matrix units' kernels are bound as the first set's, so where those
        // take a long piece's experts the two sets' must be the same.
        let alt = match kq_alt.as_ref().filter(|alt| (0..layers).any(|l| alt.many[l] != parts[l]) || alt.tiles != kq_experts.as_ref().map_or(alt.tiles, |kx| kx.tiles) || Some(alt.column) != kq_experts.as_ref().map(|kx| kx.column)) {
            Some(_) if units_take_experts => return Err(io::Error::other("the second set of shapes has other experts by expert than the first where the matrix units take a long piece's")),
            Some(alt) => {
                let alt_parts = alt.many.clone();
                let on = |l: usize, w: &Buffer| binds_of(&alt_parts, alt.column, l, w);
                Some(Box::new(batch::Shaped {
                    hot: hot_buffers.iter().enumerate().map(|(l, w)| on(l, w)).collect(),
                    scratch: (0..layers).map(|l| on(l, &p)).collect(),
                    scratch_big: (0..layers).map(|l| on(l, &scores)).collect(),
                    tiles: alt.tiles,
                    column: alt.column,
                    parts: alt_parts.clone(),
                    long: long_alt,
                }))
            }
            None => None,
        };
        let grouped = Grouped {
            kernels: grouped_kernels,
            parts: parts.clone(),
            hot: hot_buffers.iter().enumerate().map(|(l, w)| on(l, w)).collect(),
            scratch: (0..layers).map(|l| on(l, &p)).collect(),
            scratch_big: (0..layers).map(|l| on(l, &scores)).collect(),
            big: scores.clone(),
            big_slots,
            act: gpu.bind(&pipes[grouped_kernels[3]], &[&g_up, &act_experts]),
            sum: gpu.bind(&pipes[grouped_kernels[4]], &[&take, &picked, &n, &moe_gpu]),
            columns,
            columns_down,
            xrow,
            take,
            tiles: kq_experts.as_ref().map_or([[k::many_tiles(ff, k::period(words(d))) as u32, 1], [k::many_tiles(d, k::period(words(ff))) as u32, 1]], |kx| kx.tiles),
            // A slot's first word, or of K-quants its first vec4 (kquant_kernels::experts_many).
            unit: (store.expert_bytes() / if kq_experts.is_some() { 16 } else { 4 }) as u32,
            units_of: ones.iter().map(|&own| (own / if kq_experts.is_some() { 16 } else { 4 }) as u32).collect(),
            column,
            long,
            short_from: if set.many.shapes().is_some_and(|s| kq_experts.is_some() && s.iter().all(|s| s.alt > 0)) { batch::KQ_BY_EXPERT_FROM } else { [batch::BY_EXPERT_FROM; 2] },
            // kquant_many's price, where its kernels take every long piece's experts (no units' kernels in their place).
            pair_price: (kq_experts.is_some() && set.many.shapes().is_some() && !units_take_experts).then_some(crate::kquant_many::PAIR_MS),
            rounded: None,
            beside: (swiglu_beside, gpu.bind(&pipes[swiglu_beside], &[&gu, &act, &g_up])),
            shared: Default::default(),
            whole: false,
            room: room_now,
            slots: slots_now,
            to: p.clone(),
            sums: moe_gpu.clone(),
            from: from_hosts.clone().map(|(buffer, at, _)| (buffer, at, gpu.event(), false)),
            from_raw: from_hosts.map(|(_, _, raw)| raw),
            rounds: 0,
            packed: vec![],
            short_in,
            alt,
        };
        let run_experts = run_kernels.map(|kernels| {
            let on = super::run_experts::On { params: &params, routed: &routed, hm: &hm, act_experts: &act_experts, g_up: &g_up, downs: &n, mix: &moe_gpu, hot: &hot_buffers };
            super::run_experts::RunExperts::new(&gpu, &pipes, &kernels, on, d, ff, used)
        });
        // KEYHOLE_PAIRS: a pair's second piece's runs, each bound to its own rows where it has
        // them, its picks through the layer's part of the mask as above (`Pair`, pairs.rs). Its x
        // and h′ live in rows no other run uses while they wait: up to the n-gram layer in the
        // attention's (qkv and q), which no layer before the first attention layer uses; from
        // there on in the n-gram layer's (its outputs and c_s), which no later layer uses.
        let attending: Vec<usize> = late.iter().map(|t| t.0).collect();
        let homes = qkv_row >= dd && heads * dim >= d && (0..=ple_layer + 1).all(|l| !attending.contains(&l));
        let pair = pair_rows.filter(|_| homes).map(|[route2, w2, picked2, routed2]| {
            let params2 = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
            let home = |l: usize| if l <= ple_layer { (&qkv, &q) } else { (&ple_out, &ple_cs) };
            let bound = bound.borrow();
            let jobs = (layer.iter().enumerate())
                .map(|(l, jobs)| {
                    let (x2, hm2) = home(l);
                    let mut own = vec![(&params, &params2), (&x, x2), (&hm, hm2), (&route_out, &route2), (&w_ffn, &w2), (&picked, &picked2), (&routed, &routed2)];
                    if let Some((sum2, ..)) = &cpu_in2 {
                        own.push((&cpu_in, sum2));
                    }
                    if let Some(lx) = &long_x {
                        own.push((&lx.host[0].0, &lx.host[1].0));
                    }
                    if let Some((_, _, [_, hm16, _], second)) = &in16 {
                        own.push((hm16, second)); // read behind the picks, as h′
                    }
                    if let Some([first, second]) = &experts16 {
                        own.push((first, second));
                    }
                    let layer_mask = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &mask, offset: l as u64 * MASKS, size: wgpu::BufferSize::new(MASK) });
                    let entries = [route2.as_entire_binding(), picked2.as_entire_binding(), slots[l].as_entire_binding(), routed2.as_entire_binding(), layer_mask, rule.as_entire_binding()];
                    let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
                    let picks = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[pick].get_bind_group_layout(0), entries: &entries });
                    let on = |list: &[Job]| -> Vec<Job> {
                        (list.iter())
                            .map(|j| match j.kernel == pick {
                                true => Job { kernel: pick, bind: picks.clone(), grid: j.grid, per: j.per, bytes: j.bytes, batch: None, alt: None },
                                false => super::pairs::rebound(&gpu, &pipes, &bound, &own, std::slice::from_ref(j)).remove(0),
                            })
                            .collect()
                    };
                    Layer { mixer: on(&jobs.mixer), rest: on(&jobs.rest), vram: on(&jobs.vram), shared: jobs.shared, guess: on(&jobs.guess), send: on(&jobs.send), hand: None }
                })
                .collect();
            let on2 = |l: usize, w: &Buffer| {
                let hm2 = home(l).1;
                [gpu.bind(by(l, 0), &[&grouped.columns, w, hm2, &g_up, &grouped.xrow]), gpu.bind(by(l, 1), &[&grouped.columns, w, hm2, &act_experts, &grouped.xrow]), gpu.bind(by(l, 2), &[&grouped.columns_down, w, &g_up, &n, &same])]
            };
            let (x2, hm2) = home(layers - 1);
            let rows = [(&x, x2, dd), (&hm, hm2, d), (&route_out, &route2, experts + 1), (&w_ffn, &w2, inject), (&picked, &picked2, 3 * used)];
            let mut own: Vec<(Buffer, Buffer, u64)> = rows.iter().map(|&(to, from, words)| (to.clone(), from.clone(), 4 * words as u64)).collect();
            own.push((routed.clone(), routed2.clone(), 112));
            if let Some((sum2, ..)) = &cpu_in2 {
                own.push((cpu_in.clone(), sum2.clone(), 4 * d as u64)); // B's last layer's CPU sum, for the output
            }
            let from_hosts2 = [0, 1].map(|_| gpu.host_raw((p.size() / one as u64 * one as u64).max(256), true));
            Box::new(super::pairs::Pair {
                jobs,
                params: params2,
                hm: (0..layers).map(|l| home(l).1.clone()).collect(),
                moved: (ple_layer, qkv.clone(), ple_out.clone(), (dd * 4) as u64),
                picked: picked2.clone(),
                own,
                staging: [gpu.staging((max * 3 * used * 4) as u64), gpu.staging((max * d * 4) as u64), gpu.staging(guess.size())],
                hot: hot_buffers.iter().enumerate().map(|(l, w)| on2(l, w)).collect(),
                scratch: (0..layers).map(|l| on2(l, &p)).collect(),
                scratch_big: (0..layers).map(|l| on2(l, &grouped.big)).collect(),
                sum: gpu.bind(&pipes[grouped_kernels[4]], &[&grouped.take, &picked2, &n, &moe_gpu]),
                from: from_hosts2.clone().map(|(buffer, at, _)| (buffer, at, gpu.event(), false)),
                from_raw: from_hosts2.map(|(_, _, raw)| raw),
                rounds: 0,
                short_in: match kq_experts {
                    None => hot_buffers.iter().enumerate().map(|(l, w)| gpu.bind(&pipes[in_by_expert], &[&grouped.columns, w, home(l).1, &act_experts, &grouped.xrow])).collect(),
                    Some(_) => vec![],
                },
                cpu_in: cpu_in2.as_ref().map(|(sum2, _, _, at)| (sum2.clone(), *at)),
            })
        });
        // The 16-bit chain's inputs and activations, and its bindings for each piece of a pair, each place of the weights and each layer.
        let mut grouped = grouped;
        grouped.rounded = rounded_parts.map(|(parts, _, sum, forms)| {
            // Twice the pairs of a round in 32 bits: as 16-bit floats their outputs take the same room.
            let pairs = 2 * room;
            // An expert's activations begin at a whole tile of 16 (`rounded::columns`): up to 15 places more for each.
            let h16 = gpu.storage(((pairs + 16 * experts) * ff * 2) as u64);
            let (columns, columns_down, xrow) = (floats(4 * pairs), floats(4 * pairs), floats(pairs));
            let same = gpu.weights(&slot_bytes(&(0..pairs as u32).collect::<Vec<u32>>()));
            // Each piece of a pair: its picks' weights and its h′.
            let pieces: Vec<(Buffer, Buffer)> = std::iter::once(picked.clone()).chain(pair.as_ref().map(|pair| pair.picked.clone())).zip(experts16.clone().expect("the experts' inputs")).collect();
            let sums = pieces.iter().map(|(picked, _)| gpu.bind(&pipes[sum], &[&grouped.take, picked, &n, &moe_gpu])).collect();
            let on = |x16: &Buffer, w: &dyn Fn(usize) -> Buffer| -> Vec<Option<[BindGroup; 2]>> { parts.iter().enumerate().map(|(l, parts)| parts.map(|parts| [gpu.bind(&pipes[parts[0]], &[&columns, &w(l), x16, &h16, &xrow]), gpu.bind(&pipes[parts[1]], &[&columns_down, &w(l), &h16, &n, &same])])).collect() };
            let binds = pieces.iter().map(|(_, x16)| [on(x16, &|l| hot_buffers[l].clone()), on(x16, &|_| p.clone()), on(x16, &|_| scores.clone())]).collect();
            // A workgroup of the first kernel makes 32 rows of gate and the same of up.
            let tiles = [ff / (forms[0].rt as usize / 2), d / forms[1].rt as usize].map(|t| [t as u32, 1]);
            batch::Rounded { first: crate::mma::rounded::first_layer(), costs: crate::mma::rounded::costs(), sparse: (0..layers).map(|l| packing_of(l, "attn_q.weight").is_some()).collect(), parts, binds, sum: (sum, sums), columns, columns_down, xrow, column: forms.map(|form| form.pt as usize), tiles, beside: gpu.bind(&pipes[swiglu_beside], &[&gu, &act, &h16]) }
        });
        // The hot set goes to VRAM through RAM, 16 experts a time; then RAM gets what a cache
        // would hold after the warm-up, oldest first so that its own order of eviction is right.
        let mut packed = vec![0u8; 16 * one];
        let ids: Vec<u32> = (0..(layers * experts) as u32).filter(|&id| hot[id as usize]).collect();
        let (mut reading, mut writing, mut into_block) = (0.0, 0.0, (0.0, 0)); // with KEYHOLE_TIMES, below
        // The drive goes on with the next ones while these are packed, or waited for, where RAM has room for both.
        let ahead = store.slots >= 64;
        let into_ram = &recent[recent.len().saturating_sub(store.slots)..];
        let (mut chunks, mut here) = (ids.chunks(16).peekable(), 0);
        while let Some(chunk) = chunks.next() {
            let t = Instant::now();
            store.get(chunk)?;
            if let (true, Some(next)) = (ahead, chunks.peek()) {
                store.prefetch(next)?;
            }
            let read = t.elapsed().as_secs_f64();
            pack(&store, chunk, &mut packed);
            for (&id, from) in chunk.iter().zip(packed.chunks_exact(one)) {
                let own = ones[id as usize / experts]; // its layer's slot
                gpu.queue.write_buffer(&hot_buffers[id as usize / experts], slot[id as usize] as u64 * own as u64, &from[..own]);
            }
            gpu.wait();
            let written = t.elapsed().as_secs_f64() - read;
            (reading, writing) = (reading + read, writing + written);
            if chunk.iter().any(|&id| home[id as usize / experts] == shared) {
                into_block = (into_block.0 + written, into_block.1 + 1);
            }
            here += chunk.len();
            progress::loading(layers, experts, (&ids, here), (into_ram, 0));
        }
        let t_hot = t_open.elapsed().as_secs_f64();
        let (mut chunks, mut here) = (into_ram.chunks(16).peekable(), 0);
        while let Some(chunk) = chunks.next() {
            if let (true, Some(next)) = (ahead, chunks.peek()) {
                store.prefetch(next)?;
            }
            store.get(chunk)?;
            here += chunk.len();
            progress::loading(layers, experts, (&ids, ids.len()), (into_ram, here));
        }
        store.loaded();
        store.read_ahead = [0; 2]; // counts what a text asks for
        if let Some(looks) = head.as_mut().and_then(|head| head.looks.as_mut()) {
            let mb = looks.bytes() as f64 / 1e6;
            if let Some((made, waited)) = looks.finish(&gpu) {
                println!("  a draft step finds its ten by a first look at the list, {mb:.1} MB (KEYHOLE_HEAD_LOOK=0: in all of it), made in {made:.2} s beside the load, {waited:.2} s of them waited for");
            }
        }
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            let probe = probe.map_or(String::new(), |(_, secs)| format!(", {secs:.2} s of it learning the budget"));
            let block = if into_block.1 > 0 { format!(", {:.2} s of it the {} pieces into the rows' block", into_block.0, into_block.1) } else { String::new() };
            let t = t_open.elapsed().as_secs_f64();
            println!("  the load's time: {t_before:.2} s until the shared buffers are sized{probe}, {:.2} s to make them in {tries} tries, {:.2} s to fill VRAM's experts ({reading:.2} s reading, {writing:.2} s packing and writing in {} pieces{block}), {:.2} s RAM's", t_made - t_before, t_hot - t_made, ids.len().div_ceil(16), t - t_hot);
        }
        // From here on RAM lets go of its least worthy expert, not of the one unused the longest
        // (store.rs): every position then ends with `store.token()`.
        if by_worth {
            store.keep_by_worth(400);
        }

        // The scratch's experts laid out by the GPU from the store's RAM, without the CPU's packing
        // (direct.rs; KEYHOLE_SCRATCH_RAM=0 turns it off): the RAM is taken once a long read needs it, not here.
        let given = ram_slots + (ram_given - ram_bytes) / one; // the experts the RAM given holds, the pool's share among them
        let direct = super::direct::Direct::new(&gpu, &mut store, (grouped.to.size() as usize / one).max(grouped.big_slots), given);
        if let Some((gb, pieces)) = direct.as_ref().and_then(|d| d.asked()).filter(|_| std::env::var_os("KEYHOLE_TIMES").is_some()) {
            println!("  the scratch: its experts to be laid out by the GPU from {gb:.1} GB of the store's RAM in {pieces} pieces, taken on a thread of its own once a long read first needs it");
        }
        // The hand-off's memory, for the positions of a short run.
        // With the picks that write h′ and themselves into it (k::pick_host), memory a kernel binds,
        // and the card caches: in memory it does not (`Gpu::host_word`), the picks' kernel waited
        // for its writes, some 2 us a layer where it wrote the picks alone and 5 where h′ too.
        let x_bytes = (short * (d * 4 + 12 * used)) as u64;
        let ((x_host, x_back), (cpu_host, cpu_out)) = (if pick_host.is_some() { gpu.host_storage(x_bytes, true) } else { gpu.host(x_bytes, true) }, gpu.host((short * d) as u64 * 4, false));
        if let Some(kernel) = pick_host {
            for (l, jobs) in layer.iter_mut().enumerate() {
                let layer_mask = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &mask, offset: l as u64 * MASKS, size: wgpu::BufferSize::new(MASK) });
                let entries = [route_out.as_entire_binding(), picked.as_entire_binding(), slots[l].as_entire_binding(), routed.as_entire_binding(), layer_mask, rule.as_entire_binding(), params.as_entire_binding(), hm.as_entire_binding(), x_host.as_entire_binding()];
                let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
                let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[kernel].get_bind_group_layout(0), entries: &entries });
                jobs.hand = Some(Job { kernel, bind, grid: [1, 1, 1], per: Per::X, bytes: 0, batch: None, alt: None });
            }
        }
        let (start_host, start_out) = gpu.host((short * 2 * d) as u64 * 4, false);
        let (mask_host, mask_out) = gpu.host(layers as u64 * MASKS, false);
        let (moved_host, moved_out, moved_raw) = gpu.host_raw((moved_room * one) as u64, false);
        // Where the moves' leavers go back into RAM from (`Back`): memory the CPU caches, as it reads it.
        let back = match std::env::var_os("KEYHOLE_BACK").is_some_and(|v| v == "0") {
            true => None,
            false => {
                let (buffer, at, raw) = gpu.host_raw((moved_room * one) as u64, true);
                let back = Back::new(&gpu, buffer, at);
                store.copies_from(back.watcher(&gpu));
                Some((back, raw))
            }
        };
        let (back, back_raw) = back.map_or((None, None), |(back, raw)| (Some(back), Some(raw)));
        // With a copy engine, a pass's moves are copied on it, beside the draft steps (`Qwen4::moves_dma`).
        let copier = gpu.dma.is_some().then(|| super::moves::Copier { hot: hot_raw, moved: moved_raw, back: back_raw, at: hot_at });
        let rows = Rows {
            picked_staging: gpu.staging((max * 3 * used * 4) as u64),
            guess_staging: gpu.staging(guess.size()),
            guess,
            x_staging: gpu.staging((max * d * 4) as u64),
            record_staging: gpu.staging(record_buffer.size()),
            last,
        };
        // From here on a buffer is wgpu's again: what is made after the load (the record's room,
        // whatever a later caller makes for one request) is dropped again, and memory of a
        // buffer's own would stay.
        gpu.own = false;
        let mut m = Qwen4 {
            late: super::moves::Late::default(),
            pieces: None,
            direct,
            head,
            in_vram: ids.len(),
            vram: gpu.vram(),
            slot,
            slots,
            hot: hot_buffers,
            shared_memories: shared_memories.iter().zip(&shared_buffers).map(|(&m, b)| (m, b.size())).collect(),
            first,
            ones,
            key_bytes,
            home,
            held,
            kept_first: first,
            head_room: head_room.is_ok().then_some([shared, shared + 1]),
            // Without it, no reach of the head's counts (`make_room`, `has_room`): 0.
            head_first: if head_room.is_ok() { head_first } else { 0 },
            kept_head_first: if head_room.is_ok() { head_first } else { 0 },
            head_room_note: head_room.as_ref().err().filter(|why| !why.is_empty()).map(|why| format!("  KEYHOLE_HEAD_ROOM asked for, not taken: {why}")),
            warm: warm_uses,
            mover,
            room_x,
            lend: block.map(|(_, at, bytes, holes, _, _)| Lend { holes, rows: at.into_iter().zip(widths.map(|w| w as u64 * 4)).collect(), buffer: shared, out: false, scratch, bytes, given: vec![], coming: vec![], since: 0 }),
            probe,
            still: false,
            moves: BY_MODE,
            recent: tiers::Recent::new(layers * experts, tiers::HALF),
            by_worth,
            copy_asked: vec![0; layers * experts],
            copies_now: 0,
            keeps_copies: false,
            written: vec![0; layers * experts],
            seeded: vec![0; layers * experts],
            written_first: std::env::var_os("KEYHOLE_WRITTEN").map_or(true, |v| v != "0"),
            kv16,
            turn: [0; 8],
            drafted: [[0; SHORT]; SHORT],
            moves_due: 0,
            pass_step: false,
            guess: None,
            guess_out: false,
            behind_last: None,
            behind_made: None,
            head_wait: None,
            head_read: None,
            chain_now: None,
            ready: [false; 3],
            ready_ok: false,
            few,
            guessed: [[0; 2]; 2],
            chained: [0; 2],
            draft,
            lookup: (copied > 0).then(draft::lookup).flatten(),
            sure: BY_RULE,
            sampled: None,
            draws: None,
            head_ten: vec![],
            rejecting: vec![],
            rejects: [0; 4],
            copies,
            ring: 0,
            replay: replay_kernel.map(|kernel| super::replay::Replay { kernel, binds: replay_binds, params: replay_params, groups: values as u32 }),
            hist: hist_at,
            hist_kept,
            left: vec![],
            unkept: vec![],
            trading: moves::Rule::of(false),
            back,
            long: LONG,
            scratch_from: None,
            trades: super::trades_from(store.slots, layers * experts, ids.len()),
            grouped,
            pair,
            moved_host,
            moved_out,
            moved_room,
            copier,
            copying: vec![],
            zeros: Default::default(),
            many: vec![],
            no_wait: false,
            wanted: 1,
            wants: vec![0; layers * experts],
            read_rule: ReadRule::from_env(layers * experts)?,
            table: vec![],
            kept: vec![],
            mask,
            mask_host,
            mask_out,
            mask_exact: true,
            rule,
            stand: 0,
            wait: 1,
            share: 0.0,
            batch_max: max,
            made: max,
            broken: false,
            store,
            layers,
            vocab,
            experts,
            used,
            ctx,
            pos: 0,
            d,
            embedding: embd.offset,
            embed_typ: embd.typ,
            row_reads,
            ngram_reads,
            rows_waited: 0.0,
            ngram,
            before: [None; 2],
            image_token,
            pictures: vec![],
            rope,
            turns,
            turned: false,
            stages: Default::default(),
            events: (0..layers).map(|_| [gpu.event(), gpu.event()]).collect(),
            warm_up,
            run_experts,
            busy: busy::Busy::new(&gpu),
            split,
            cpu_share: 0.0,
            logits_staging: gpu.staging((short * vocab) as u64 * 4),
            logits_ram: encode::between().then(|| {
                let (buffer, at) = gpu.host((short * vocab) as u64 * 4, true);
                (buffer, at as *const u8, gpu.event())
            }),
            pipes,
            shapes: std::iter::once(set).chain(twin).collect(),
            shapes_now: 0,
            tune: tune_state,
            kinds,
            labels,
            layer,
            output,
            output_all,
            logits_all,
            short,
            params,
            h,
            hm,
            picked,
            outer,
            cpu_in,
            ple_in,
            state,
            raws,
            pooled: pooleds,
            filed: shared_buffers[..2 * late.len()].to_vec(),
            attn_rows: [q.clone(), qkv.clone(), att.clone(), chosen.clone()],
            raw_ring,
            went_back: usize::MAX,
            checkpoints: vec![],
            read16,
            fast: false,
            pinned: [None; keep::STAYS],
            spare: vec![],
            logits_buffer,
            record_buffer,
            rows,
            start_host,
            start_out,
            x_host,
            x_back,
            cpu_host,
            cpu_out,
            cpu_bar,
            long_x,
            sending: super::batch::Sending::new(&gpu),
            logits: vec![0.0; vocab],
            sum: vec![0.0; short * d],
            stats: Stats::default(),
            record: false,
            passes: None,
            inputs: vec![],
            mixed: vec![],
            routed: vec![],
            marks: None,
            seen: None,
            sums_written: Default::default(),
            stale: vec![],
            trace: std::env::var_os("KEYHOLE_TRACE").map(|path| io::BufWriter::new(File::create(path).expect("KEYHOLE_TRACE names a file that cannot be written"))),
            times: std::env::var_os("KEYHOLE_TIMES").map(|_| Times::default()),
            jobs: jobs::Jobs::asked(&gpu, layers),
            scores: crate::scores::Scores::from_env(&g, layers, experts, d, used)?,
            watch: std::env::var_os("KEYHOLE_BUDGET").filter(|v| v != "0").map(|_| Watch { since: Instant::now(), last: Instant::now(), tokens: 0, longest: 0.0, parts: [0.0; 3], clock: [0.0; 2] }),
            ahead: vec![],
            reels: Default::default(),
            kvram,
            dump: None,
            gpu,
        };
        m.lent_right();
        // How a written token's moves choose, by whether they arrive late (moves.rs `Rule`).
        m.trading = moves::Rule::of(m.late_on());
        m.recent = tiers::Recent::new(layers * experts, m.trading.half);
        if m.trading != moves::Rule::of(false) {
            let back = if m.trading.back { ", the drafts taken back counted (KEYHOLE_TRADES=back)" } else { "" };
            println!("  a written token's moves trade between the layers that share a buffer of VRAM{back} (KEYHOLE_TRADES=own: each layer by itself)");
        }
        // A new tune's first load: a run of each kind with its shapes (twin.rs `first_run`), and then its crash marker goes.
        // A first run that fails is the tune's failure, as a crash is: the marker stays, saying why, and the next load
        // runs the defaults.
        if let Some(marked) = marked {
            match m.first_run() {
                Ok((ran, true)) => {
                    marked.ran();
                    println!("  the first run with this card's new tune: {ran}; its crash marker is gone");
                }
                // Less than the whole first run (a smaller batch or context): the marker goes, and the tune stays new, so
                // that a load that can run all of it does.
                Ok((ran, false)) => {
                    drop(marked);
                    println!("  the first run with this card's new tune: {ran}, as this load's batch and context hold; its crash marker is gone, and a load that holds more runs all of it");
                }
                Err(e) => {
                    marked.failed(&e.to_string());
                    return Err(io::Error::other(format!("the first run with this card's new tune failed ({e}): the next load runs the defaults; keyhole-cli tune --check (under a minute) checks the tune again")));
                }
            }
        }
        Ok(m)
    }
}
