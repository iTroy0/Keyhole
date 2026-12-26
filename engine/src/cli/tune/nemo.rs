//! The two parts of a tune of NemoChonk-Nano's (`tune --part`, each in a process of its own): the race of its products' shapes on
//! made-up weights, and the verdict on what won, in a load of the model with both sets (keyhole_engine::nemo::tune). What they write
//! for the tune is what Qwen4's parts write.

use super::{PROGRESS, fixture, has_room, judged, number, tokens};
use crate::cli::flags::{count, flag, word};
use keyhole_engine::gguf::Gguf;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::json::{Json, object};
use keyhole_engine::nemo::{self, Opening, shape::Shape, tune::{self, race, verdict}};
use keyhole_engine::nemo_kernels::products::Shapes;
use keyhole_engine::tiers::Trace;
use keyhole_engine::tune::verdict::MOST_ROUNDS;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The race of the matrices of the model whose header is `g`, its proposals written to `out`.
pub(super) fn search(g: &Gguf, args: &[String], out: &Path) -> io::Result<()> {
    let until = Instant::now() + Duration::from_secs(count(args, "--search-s", 240, 10, 3600)? as u64);
    let shape = Shape::of(g).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let gpu = Gpu::without_units().map_err(io::Error::other)?;
    let matrices = tune::matrices(&shape);
    has_room(&gpu, race::needs(&matrices))?;
    println!("{}, driver {}", gpu.name, gpu.driver);
    let found = race::race(&gpu, &matrices, shape.vocab, count(args, "--rounds", 3, 1, 100)?, until, &mut |done, total| println!("{PROGRESS}kernels {done} {total}"));
    found.lines.iter().for_each(|l| println!("{l}"));
    found.not_bits.iter().for_each(|n| println!("NOT THE BITS: {n}"));
    let proposals = found.won.iter().map(|w| object([("part", tune::part(&w.named).word().into()), ("entry", w.named.to_string().into()), ("default_us", number(w.default_us, 2)), ("us", number(w.us, 2))])).collect();
    let json = object([
        ("proposals", Json::Array(proposals)),
        ("not_bits", Json::Array(found.not_bits.iter().map(|s| Json::from(s.as_str())).collect())),
        ("kernels", found.kernels.into()),
        ("seconds", number(found.seconds, 1)),
    ]);
    std::fs::write(out, json.to_string())
}

/// The verdict on the shapes that `lists` name against the defaults, written to `out`.
pub(super) fn verdict(model: &Path, lists: &[String], args: &[String], out: &Path) -> io::Result<()> {
    let over: Shapes = lists.join(",").parse().map_err(io::Error::other)?;
    let warm = match word(args, "--warm", "a file (a warm-up trace)")? {
        Some(f) => PathBuf::from(f),
        None => fixture("nemo-warm-1200.bin")?,
    };
    // The fixture's requests one behind another: how many there are, and before each its length.
    let (all, mut text) = (tokens(&fixture("nemo-requests.bin")?)?, vec![]);
    let mut rest = &all[1..];
    while let Some((&n, more)) = rest.split_first() {
        let (request, behind) = more.split_at(n as usize);
        text.extend_from_slice(request);
        rest = behind;
    }
    let base = count(args, "--session-rounds", 3, 3, 100)?;
    println!("{PROGRESS}tokens 0 {}", text.len()); // the load first: told, so that a slow one is not taken for a stop
    let how = Opening {
        vram: flag(args, "--vram-gb", f64::INFINITY)?,
        ram: (flag(args, "--ram-gb", 16.0)? * 1e9) as usize,
        ctx: count(args, "--ctx", 32_768, 1024, nemo::CTX)?,
        rows: nemo::RUN,
        logits: nemo::SHORT,
        twin: false,
        still: true,
        record: false,
        top: None,
        head: None, // its products are of the model's sizes, or keep their defaults
        list: None,
        shapes: Some([Shapes::default(), over]),
    };
    let mut m = nemo::open(model, &keyhole_engine::sources::read_model(model)?, &Trace::read(&warm)?, how)?;
    text.truncate(m.sizes.ctx);
    let found = verdict::session(&mut m, &text, base, &mut |done, total| println!("{PROGRESS}tokens {done} {total}"), &mut |j, added| {
        let interval = |i: usize| format!("{:+.2}% \u{b1} {:.2}%", 1e2 * j[i].gain, 1e2 * j[i].noise);
        println!("the session goes on, round {} of at most {}: writing {}, reading {}: an interval spans 2%", base + added[0] + 1, MOST_ROUNDS * base, interval(0), interval(1));
    })?;
    let json = match found {
        Err(why) => object([("bits_differ", why.into())]),
        Ok((measured, [writes, reads, _], added)) => {
            println!("the session: {} rounds ({} more), {} tokens written and {} read by every arm, in {:.1} s", base + added[0], added[0], measured.written, measured.read, measured.seconds);
            for (name, j, runs) in [("writing", &writes, &measured.passes), ("reading", &reads, &measured.pieces)] {
                let of = |arm: usize| runs.iter().filter(|r| r.arm == arm).map(|r| 1e3 * r.seconds).sum::<f64>() / j.runs.max(1) as f64;
                println!("{name}: ms of the GPU's own work a run, by arm (the defaults, the candidate, the defaults again): {:.3}, {:.3}, {:.3}", of(0), of(1), of(2));
                println!("{name}: the candidate {:+.2}% of the GPU's time saved, the noise {:.2}% (the interval's half width {:.2}%, the defaults' second arm {:+.2}%), of {} runs", 1e2 * j.gain, 1e2 * j.noise, 1e2 * j.half, 1e2 * j.again, j.runs);
            }
            object([
                ("writes", judged(&writes)),
                ("reads", judged(&reads)),
                ("long", Json::Null),
                ("passes", measured.passes.len().into()),
                ("pieces", measured.pieces.len().into()),
                ("long_pieces", 0usize.into()),
                ("extensions", added[0].into()),
                ("long_extensions", 0usize.into()),
                ("seconds", number(measured.seconds, 1)),
            ])
        }
    };
    std::fs::write(out, json.to_string())
}
