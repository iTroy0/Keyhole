//! The model of `serve` and `chat`, opened by the architecture its file names, and what a start of NemoChonk-Nano refuses before
//! that: every flag and switch that is another model's. It has exact mode alone, its drafting head's rule is fixed (`--head FILE`,
//! without --draft and --sure), and a flag that did nothing would leave its user thinking that it did.

use super::chat::{Loading, open_qwen};
use keyhole_engine::gguf::Gguf;
use keyhole_engine::model::Model;
use keyhole_engine::nemo::{self, Opening};
use keyhole_engine::tiers::Trace;
use std::io;
use std::path::Path;

/// The flags that a start of NemoChonk-Nano takes, and whether a value follows each: those of either command, then `serve`'s
/// own and `chat`'s. --twin runs it on the CPU, by the kernels' twins: slow, the same text, for a check on a PC whose card is
/// busy or cannot hold it.
const FLAGS: [(&str, bool); 5] = [("--ctx", true), ("--vram-gb", true), ("--ram-gb", true), ("--head", true), ("--twin", false)];
const SERVES: [(&str, bool); 4] = [("--port", true), ("--name", true), ("--vision", true), ("--picture-tokens", true)];
const CHATS: [(&str, bool); 7] = [
    ("--reasoning", true),
    ("--temperature", true),
    ("--top-p", true),
    ("--top-k", true),
    ("--seed", true),
    ("--tokens", true),
    ("--show-reasoning", false),
];

/// The variables that would change another model's weights at the load, each a file's name. Empty is off for all of them, and
/// 0 where the second says so: the store takes any other KEYHOLE_MIX for a file (store/copy.rs `mix`).
const SWITCHES: [(&str, bool); 3] = [("KEYHOLE_LORA", true), ("KEYHOLE_MIX", false), ("KEYHOLE_FIXED8", true)];

/// GB of experts that the twin holds in its VRAM, which is RAM, where --vram-gb does not say.
const TWIN: f64 = 4.0;

/// Whether the file is of NemoChonk-Nano's architecture.
pub fn is_nemo(g: &Gguf) -> bool {
    g.strings.get("general.architecture").is_some_and(|a| a == nemo::shape::ARCH)
}

/// Refuses, before the load, the flags and switches of a start that are not the model's whose header is `g`.
pub fn own_flags(args: &[String], g: &Gguf) -> io::Result<()> {
    let others = is_nemo(g).then(|| others(args, &|name| std::env::var(name).ok())).flatten();
    others.map_or(Ok(()), |why| Err(io::Error::new(io::ErrorKind::InvalidInput, why)))
}

/// The error `e` of a start's flags, read before the model's header is; or, where the model is NemoChonk-Nano and a flag is
/// not, that flag's refusal, for a value put right would be refused all the same. The header is read for it only here, where
/// the start has failed.
pub fn own_error(args: &[String], model: &Path, e: io::Error) -> io::Error {
    keyhole_engine::gguf::read(model).ok().and_then(|g| own_flags(args, &g).err()).unwrap_or(e)
}

/// What of a start's flags and switches is not NemoChonk-Nano's, in a sentence; None where all are. The start is `chat`'s where
/// the command, the first of `args` or the one behind the program's name, says so, else `serve`'s.
pub fn others(args: &[String], switch: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    let own = if args.iter().take(2).any(|a| a == "chat") { &CHATS[..] } else { &SERVES[..] };
    let flags: Vec<&(&str, bool)> = FLAGS.iter().chain(own).collect();
    let (mut found, mut rest) = (vec![], args.iter());
    while let Some(arg) = rest.next() {
        match flags.iter().find(|(name, _)| arg == name) {
            Some((_, true)) => drop(rest.next()),
            Some(_) => {}
            None if arg.starts_with("--") => found.push(arg.clone()),
            None => {}
        }
    }
    found.extend(SWITCHES.iter().filter(|(name, off)| switch(name).is_some_and(|v| !(v.is_empty() || *off && v == "0"))).map(|(name, _)| name.to_string()));
    let taken: Vec<&str> = flags.iter().map(|f| f.0).collect();
    (!found.is_empty()).then(|| format!("{} {} not for this model (NemoChonk-Nano), which waits for every expert it picks and runs its file's weights as they are; its flags: {}", found.join(", "), if found.len() == 1 { "is" } else { "are" }, taken.join(", ")))
}

/// Opens the model whose header is `g`, with what `loading` read of the command line.
pub fn open_model(model: &Path, g: &Gguf, warm: &Trace, vram_gb: f64, ram_gb: f64, ctx: usize, loading: Loading) -> io::Result<Box<dyn Model>> {
    if !is_nemo(g) {
        return Ok(Box::new(open_qwen(model, warm, vram_gb, ram_gb, ctx, loading)?));
    }
    let vram = if loading.twin && vram_gb.is_infinite() { TWIN } else { vram_gb };
    let how = Opening { vram, ram: (ram_gb * 1e9) as usize, ctx, rows: nemo::RUN, logits: nemo::SHORT, twin: loading.twin, still: false, record: false, top: None, head: loading.head.0.map(|head| head.0), list: None, shapes: None };
    Ok(Box::new(nemo::open(model, g, warm, how)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_another_model_s_is_refused_by_name() {
        let asked = |line: &str, set: &[(&str, &str)]| {
            let args: Vec<String> = line.split(' ').map(String::from).collect();
            others(&args, &|name| set.iter().find(|s| s.0 == name).map(|s| s.1.to_string())).unwrap_or_default()
        };
        for line in ["engine serve m w --port 8081 --ctx 32768 --ram-gb 20 --vram-gb 7 --name --mine --head h.gguf --twin --vision v.gguf --picture-tokens 512", "engine chat m w --reasoning low --temperature 0 --top-p 1 --top-k 0 --seed 2 --tokens 50 --head h.gguf --show-reasoning"] {
            assert_eq!(asked(line, &[("KEYHOLE_LORA", "0"), ("KEYHOLE_MIX", ""), ("KEYHOLE_FIXED8", "0")]), "");
        }
        for flag in ["--no-wait 0", "--wanted 2", "--mtp default", "--no-mtp", "--draft 3", "--sure 0.7", "--small-ram l.bin", "--ple p.gguf", "--shed 100", "--batch 512", "--still"] {
            let said = asked(&format!("engine serve m w --ctx 4096 {flag} --port 1"), &[]);
            assert!(said.starts_with(&format!("{} is not for this model (NemoChonk-Nano)", flag.split(' ').next().unwrap())), "{flag}: {said}");
        }
        // What the store would take for a file, and flags of the other command, which would do nothing.
        assert!(asked("engine serve m w", &[("KEYHOLE_MIX", "0")]).starts_with("KEYHOLE_MIX is not for this model"));
        assert!(asked("engine serve m w --temperature 0 --tokens 9", &[]).starts_with("--temperature, --tokens are not for this model"));
        assert!(asked("engine chat m w --port 8081 --vision v.gguf", &[]).starts_with("--port, --vision are not for this model"));
        let said = asked("engine serve m w --no-wait 0 --shed 9", &[("KEYHOLE_LORA", "a.gguf"), ("KEYHOLE_MIX", "1"), ("KEYHOLE_FIXED8", "b.gguf")]);
        assert!(said.starts_with("--no-wait, --shed, KEYHOLE_LORA, KEYHOLE_MIX, KEYHOLE_FIXED8 are not for this model"), "{said}");
    }
}
