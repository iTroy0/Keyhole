//! What the server and the commands ask of a vision encoder, whichever model it is of: which one a picture file is for
//! (`header`), what is kept of a picture until it is encoded (`Kind::hold`), how it stands in a prompt (`Marks`), and its rows
//! (`Vision`). The encoders are `qwen4_vision.rs` and `pixtral.rs`.
//!
//! And what both need on the CPU: a picture decoded by Windows' own decoder (WIC; only PNG, JPEG, GIF, WebP, BMP and TIFF files,
//! known by their first bytes, reach it: `decoded_format`), or off Windows by the `image` crate (the same less TIFF; a JPEG's
//! pixels may differ from WIC's by a few values); and `engine vision`, an encoder alone.

use crate::gguf;
use crate::gpu::{self, Gpu};
use crate::{pixtral, qwen4_vision};
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

/// Which encoder a picture file is for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    /// Qwen3.8-Flash-Next's and Qwen4-35B-A3B's (qwen4_vision.rs).
    Qwen,
    /// NemoChonk-Nano's (pixtral.rs).
    Pixtral,
}

/// What a picture file says of itself.
pub struct Header {
    pub kind: Kind,
    /// Of a picture's rows: the text model's.
    pub width: usize,
}

/// The header of the picture file at `path`, by its own word for its encoder (`clip.projector_type`) and never by a model's.
/// Refused: a file of another encoder, and one whose sizes its encoder does not take. None of its weights are read.
pub fn header(path: &Path) -> io::Result<Header> {
    let g = gguf::read(path)?;
    let kind = match g.strings.get("clip.projector_type").map(String::as_str) {
        Some("qwen3vl_merger") => Kind::Qwen,
        Some("pixtral") => Kind::Pixtral,
        other => return Err(io::Error::other(format!("{} is not a picture file the engine reads: its encoder is {}, and the engine's are qwen3vl_merger (Qwen4-35B-A3B's and Qwen3.8-Flash-Next's) and pixtral (NemoChonk-Nano's)", path.display(), other.unwrap_or("not named")))),
    };
    let width = match kind {
        Kind::Qwen => {
            qwen4_vision::fits(&g, path)?;
            g.ints["clip.vision.projection_dim"] as usize
        }
        Kind::Pixtral => {
            let sizes = pixtral::header(path)?.0;
            if sizes.longest != pixtral::size::LONGEST {
                return Err(io::Error::other(format!("{}: its pictures are up to {} pixels long, and the engine gives them up to {}", path.display(), sizes.longest, pixtral::size::LONGEST)));
            }
            sizes.out
        }
    };
    Ok(Header { kind, width })
}

impl Kind {
    /// A picture's grid of tokens (nx, ny), at most `cap` of them, and what is kept of it until it is encoded; None if the picture
    /// cannot be read. Qwen's is resized at once and kept as those pixels (3 MB at 1,024 tokens), and one is refused whose side is so
    /// long that the size rule's smallest other side takes it past the cap. NemoChonk-Nano's is kept as its file, since its resized
    /// pixels are 32-bit floats and three times that, and decoded once more when it is encoded; its rule fits any size under the cap.
    pub fn hold(self, file: &[u8], cap: usize) -> Option<([usize; 2], Vec<u8>)> {
        match self {
            Kind::Qwen => {
                let (w, h, rgb) = decode(file).ok()?;
                let (w2, h2) = qwen4_vision::target_size(w, h, qwen4_vision::MIN_TOKENS, cap);
                let grid = [w2 / 32, h2 / 32];
                (grid[0] * grid[1] <= cap).then(|| (grid, if (w2, h2) == (w, h) { rgb } else { qwen4_vision::resize(&rgb, w, h, w2, h2) }))
            }
            Kind::Pixtral => {
                let (w, h, _) = decode(file).ok()?;
                let (w2, h2) = pixtral::size::target(w, h, pixtral::size::LONGEST, cap);
                Some(([w2 / pixtral::size::UNIT, h2 / pixtral::size::UNIT], file.to_vec()))
            }
        }
    }

    /// The most tokens a picture is in the prompt unless `serve --picture-tokens` says otherwise: a larger one is resized to as
    /// many. A 1920 x 1080 screenshot is then 1344 x 768 for Qwen's encoder, 42 x 24 tokens (docs/qwen4-vision.md section 2;
    /// llama.cpp's own cap of 4,096 leaves it 2,040). By what a picture costs here
    /// (section 10 there): Qwen's encoder works in 0.24 MB of VRAM a token beside 0.15 GB of its own, and the experts' hot set
    /// leaves 0.5 GB of VRAM free, which 1,024 tokens fit (0.40 GB) and 2,040 do not (0.64 GB); a token is then a position of the
    /// prompt like any other, read at some 100 a second, and 1,024 are 3% of a context of 32,768.
    ///
    /// NemoChonk-Nano's tokens are smaller, 28 pixels a side for 32: with 1,536 a screenshot of 1280 x 800 keeps its size, 46 x 29 tokens,
    /// and one of 1920 x 1080 is 1456 x 812. Of 48 numbers in letters of 14 pixels on such a page the model wrote 8 down wrong
    /// at a cap of 1,024 and none at 1,536 or 1,792 (docs/nemochonk.md, section 13).
    pub fn cap(self) -> usize {
        match self {
            Kind::Qwen => 1024,
            Kind::Pixtral => 1536,
        }
    }

    /// The most tokens a picture can be, whatever the cap: Qwen's by llama.cpp's limit, NemoChonk-Nano's of 1540 x 1540 pixels.
    pub fn most(self) -> usize {
        match self {
            Kind::Qwen => qwen4_vision::MAX_TOKENS,
            Kind::Pixtral => (pixtral::size::LONGEST / pixtral::size::UNIT).pow(2),
        }
    }

    /// The number by which a conversation knows a picture that stands in it, of the `hash` of its file and its grid. The same file
    /// under another cap is other rows, and its tokens are the same for as long as the shorter first row is: so the grid is part of
    /// it. Not for Qwen's, where the chats kept on the drive so far know a picture by its file alone.
    pub fn identity(self, hash: u64, grid: [usize; 2]) -> u64 {
        match self {
            Kind::Qwen => hash,
            Kind::Pixtral => grid.iter().flat_map(|n| (*n as u32).to_le_bytes()).fold(hash, fnv),
        }
    }
}

/// One more byte of an FNV-1a hash.
pub fn fnv(hash: u64, byte: u8) -> u64 {
    (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3)
}

/// An encoder, read.
pub enum Vision {
    Qwen(qwen4_vision::Vision),
    Pixtral(pixtral::Vision),
}

impl Vision {
    /// Reads the picture file at `path`, for pictures of up to `cap` tokens, with what it needs of the card `gpu` (None: the engine
    /// runs by its kernels' twins). Where VRAM has no room for it, an error that says so: nothing of it is kept.
    pub fn open(path: &Path, gpu: Option<&Gpu>, cap: usize) -> io::Result<Vision> {
        match (header(path)?.kind, gpu) {
            (Kind::Qwen, Some(gpu)) => Ok(Vision::Qwen(qwen4_vision::Vision::open(path, gpu, cap)?)),
            (Kind::Qwen, None) => Err(io::Error::other("Qwen4's vision part runs on the card alone")),
            (Kind::Pixtral, gpu) => Ok(Vision::Pixtral(pixtral::Vision::open(path, gpu, cap)?)),
        }
    }

    /// How many pictures of these grids, from the first on, one `encode` takes at once; one at least.
    pub fn together(&self, grids: &[[usize; 2]]) -> usize {
        match self {
            Vision::Qwen(_) => 1,
            Vision::Pixtral(v) => v.together(grids),
        }
    }

    /// The rows of so many pictures, each given by its grid and what `Kind::hold` kept of it: `Marks::rows` of them a picture.
    pub fn encode(&mut self, gpu: Option<&Gpu>, pictures: &[([usize; 2], &[u8])]) -> io::Result<(Vec<Vec<f32>>, Report)> {
        match self {
            Vision::Qwen(v) => {
                let gpu = gpu.ok_or_else(|| io::Error::other("Qwen4's vision part runs on the card alone"))?;
                let (mut all, mut last) = (vec![], Report::default());
                for &([nx, ny], rgb) in pictures {
                    let (rows, report) = v.encode_sized(gpu, rgb, nx * 32, ny * 32);
                    assert!([rows.nx, rows.ny] == [nx, ny], "the encoder sized a picture otherwise than the prompt has it");
                    all.push(rows.rows);
                    last = Report { cpu_s: last.cpu_s + report.cpu_s, gpu_s: last.gpu_s + report.gpu_s, peak_vram: last.peak_vram.max(report.peak_vram), ..report };
                }
                Ok((all, last))
            }
            Vision::Pixtral(v) => v.encode(gpu, pictures),
        }
    }
}

/// How a picture of `[nx, ny]` tokens stands in a prompt: row by row `token` at each of its places, and where the format has
/// them a mark behind every row but the last and one behind the last.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Marks {
    pub token: u32,
    pub behind_a_row: Option<u32>,
    pub end: Option<u32>,
}

impl Marks {
    /// The picture's tokens in the prompt, in order.
    pub fn tokens(&self, [nx, ny]: [usize; 2]) -> impl Iterator<Item = u32> {
        let Marks { token, behind_a_row, end } = *self;
        (1..=ny).flat_map(move |row| std::iter::repeat_n(token, nx).chain(if row < ny { behind_a_row } else { end }))
    }

    /// How many they are.
    pub fn places(&self, grid: [usize; 2]) -> usize {
        self.rows(grid) + self.end.is_some() as usize
    }

    /// How many of them, from the first on, read a row of the encoder's where a token's embedding would stand: all but `end`.
    pub fn rows(&self, [nx, ny]: [usize; 2]) -> usize {
        nx * ny + if self.behind_a_row.is_some() { ny.saturating_sub(1) } else { 0 }
    }
}

/// How an encode went: seconds on the CPU (resize, patches, tables) and from the first upload to
/// the rows back, the process's VRAM use at its end, and with KEYHOLE_VISION_PROFILE each kind of
/// kernel's seconds on the GPU's clock ("between blocks": from a block's last kernel to the next
/// block's first, the next block's weights going in).
#[derive(Default)]
pub struct Report {
    pub cpu_s: f64,
    pub gpu_s: f64,
    pub peak_vram: Option<u64>,
    pub profile: Vec<(&'static str, f64)>,
}

/// How long the vision part waits for its VRAM when it is read (`Vision::open`), before the
/// request that brought the picture is refused: a program that has just ended gives its VRAM back
/// within some seconds; a card that stays full refuses that request, and the engine, with the
/// context it holds, goes on.
pub const VRAM_WAIT: Duration = Duration::from_secs(3);

/// Whether a picture's bytes begin as a file of a format `decode` takes: PNG, JPEG, GIF and WebP, which
/// Anthropic's API takes and so Claude Code sends; BMP, which the app sends too; and TIFF. Windows hands a
/// picture to whichever installed decoder claims its first bytes, a program's or a store's among them, and a
/// picture comes from a request: the bytes of a file a tool read, or of a page. So no other format reaches it.
fn decoded_format(bytes: &[u8]) -> bool {
    let webp = bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP";
    webp || [&b"\x89PNG\r\n\x1a\n"[..], b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM", b"II*\0", b"MM\0*"].iter().any(|m| bytes.starts_with(m))
}

/// A picture file (PNG, JPEG, GIF, WebP, BMP: `decoded_format`, less TIFF) as 8-bit RGB: (width, height,
/// [y][x][3]), by the `image` crate, off Windows. A fourth channel is dropped, not blended, as llama.cpp's
/// loader and the Windows path do, unless four are asked for ([y][x][4], RGBA); a GIF's first frame is taken. PNG, GIF and BMP give the pixels the file
/// holds, as WIC does. A JPEG's and a lossy WebP's pixels are the decoder's arithmetic (zune-jpeg's inverse DCT
/// and colour conversion, not WIC's), so the same photo may come out a few values apart from Windows', and the
/// model's words about it may differ there. TIFF, which WIC reads, is refused here: the crate is built without it.
#[cfg(not(windows))]
fn decoded(bytes: &[u8], channels: usize) -> Result<(usize, usize, Vec<u8>), String> {
    use image::ImageDecoder;
    if !decoded_format(bytes) {
        return Err("the picture is not a PNG, JPEG, GIF, WebP, BMP or TIFF file".into());
    }
    if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
        return Err("the picture is a TIFF file: off Windows only PNG, JPEG, GIF, WebP and BMP are decoded".into());
    }
    let bad = |e: image::ImageError| format!("the picture could not be decoded ({e})");
    let reader = image::ImageReader::new(io::Cursor::new(bytes)).with_guessed_format().map_err(|e| format!("the picture could not be decoded ({e})"))?;
    let decoder = reader.into_decoder().map_err(bad)?;
    let (w, h) = decoder.dimensions();
    // The size is the file's word: refuse before allocating for it (twice a phone's largest picture), as on Windows.
    if w as u64 * h as u64 > 100_000_000 {
        return Err(format!("the picture is {w} x {h}: more than 100 megapixels are refused"));
    }
    let picture = image::DynamicImage::from_decoder(decoder).map_err(bad)?;
    Ok((w as usize, h as usize, if channels == 4 { picture.into_rgba8().into_raw() } else { picture.into_rgb8().into_raw() }))
}

/// A picture file (PNG, JPEG, GIF, WebP, BMP, TIFF: `decoded_format`) as 8-bit RGB: (width, height,
/// [y][x][3]), by Windows' decoder (WIC). A fourth channel is dropped, not blended, as llama.cpp's loader does, unless
/// four are asked for ([y][x][4], RGBA).
#[cfg(windows)]
fn decoded(bytes: &[u8], channels: usize) -> Result<(usize, usize, Vec<u8>), String> {
    use windows::Win32::Graphics::Imaging::*;
    use windows::Win32::System::Com::*;
    fn wic(what: &'static str) -> impl Fn(windows::core::Error) -> String {
        move |e| format!("the picture could not be decoded ({what}: {e})")
    }
    if !decoded_format(bytes) {
        return Err("the picture is not a PNG, JPEG, GIF, WebP, BMP or TIFF file".into());
    }
    // Safety: COM calls on this thread, on interfaces that live to the end of the block.
    unsafe {
        // S_FALSE (already up) or another mode set by someone else: either way COM works on this thread.
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let factory: IWICImagingFactory = CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).map_err(wic("factory"))?;
        let stream = factory.CreateStream().map_err(wic("stream"))?;
        stream.InitializeFromMemory(bytes).map_err(wic("stream"))?;
        let decoder = factory.CreateDecoderFromStream(&stream, std::ptr::null(), WICDecodeMetadataCacheOnDemand).map_err(wic("format"))?;
        let frame = decoder.GetFrame(0).map_err(wic("frame"))?;
        let format = if channels == 4 { &GUID_WICPixelFormat32bppRGBA } else { &GUID_WICPixelFormat24bppRGB };
        let rgb = factory.CreateFormatConverter().map_err(wic("converter"))?;
        rgb.Initialize(&frame, format, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeCustom).map_err(wic("to RGB"))?;
        let (mut w, mut h) = (0, 0);
        rgb.GetSize(&mut w, &mut h).map_err(wic("size"))?;
        // The size is the file's word: refuse before allocating for it (twice a phone's largest picture).
        if w as u64 * h as u64 > 100_000_000 {
            return Err(format!("the picture is {w} x {h}: more than 100 megapixels are refused"));
        }
        let mut pixels = vec![0; w as usize * h as usize * channels];
        rgb.CopyPixels(std::ptr::null(), w * channels as u32, &mut pixels).map_err(wic("pixels"))?;
        Ok((w as usize, h as usize, pixels))
    }
}

/// A picture file as 8-bit RGB: (width, height, [y][x][3]), by Windows' decoder there and the `image` crate elsewhere
/// (`decoded`), its transparent parts in whatever colour they carry. A picture with a side of 0 has no pixels to see, and is refused here: the size rules
/// take a side of at least 1, and the request then holds the picture as one that could not be read. Windows' decoder
/// refuses such a file itself, but the `image` crate takes a GIF's size from its screen, which may be 0 by 5 around a
/// frame of 1 by 1.
pub fn decode(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    with_pixels(decoded(bytes, 3)?)
}

/// `decode` with the fourth channel, how opaque each pixel is: [y][x][4]. 255 where the file has none.
pub fn decode_rgba(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    with_pixels(decoded(bytes, 4)?)
}

fn with_pixels((w, h, pixels): (usize, usize, Vec<u8>)) -> Result<(usize, usize, Vec<u8>), String> {
    if w == 0 || h == 0 {
        return Err(format!("the picture is {w} x {h}: it has no pixels"));
    }
    Ok((w, h, pixels))
}

/// Fills `out`, rows of `row` bytes, by `make(its number, the row)`, the rows shared out among up to
/// eight threads: for rows that depend on nothing of one another (`resize`'s, whose sums are of
/// integers and so the same whichever thread makes them).
pub fn rows_beside(out: &mut [u8], row: usize, make: impl Fn(usize, &mut [u8]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let each = (out.len() / row).div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (part, rows) in out.chunks_mut(each * row).enumerate() {
            let make = &make;
            s.spawn(move || rows.chunks_exact_mut(row).enumerate().for_each(|(i, r)| make(part * each + i, r)));
        }
    });
}

/// A .npy file of f32 (as lab/qwen4_vision.py saves rows): (shape, values).
pub fn npy(path: &Path) -> io::Result<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path)?;
    let bad = |what: &str| io::Error::other(format!("{}: {what}", path.display()));
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(bad("not a .npy file"));
    }
    let (len, start) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12) };
    let header = String::from_utf8_lossy(&b[start..start + len]);
    if !header.contains("'descr': '<f4'") || !header.contains("'fortran_order': False") {
        return Err(bad("not little-endian f32 in C order"));
    }
    let dims = header.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).ok_or_else(|| bad("no shape"))?;
    let shape: Vec<usize> = dims.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse().map_err(|_| bad("a bad shape"))).collect::<io::Result<_>>()?;
    let values = gguf::f32s(&b[start + len..]);
    if values.len() != shape.iter().product::<usize>() {
        return Err(bad("data and shape disagree"));
    }
    Ok((shape, values))
}

/// Rows of `width` against a reference's, as lab/qwen4_vision.py compare: ‖a − b‖ / ‖b‖ over all
/// values, and per token the relative difference (median, largest) and the cosine (smallest).
pub fn compare(a: &[f32], b: &[f32], width: usize) -> (f64, f64, f64, f64) {
    let mut per: Vec<(f64, f64)> = a
        .chunks_exact(width)
        .zip(b.chunks_exact(width))
        .map(|(x, y)| {
            let (mut dd, mut yy, mut xx, mut xy) = (0.0, 0.0, 0.0, 0.0);
            for (&p, &q) in x.iter().zip(y) {
                let (p, q) = (p as f64, q as f64);
                (dd, yy, xx, xy) = (dd + (p - q) * (p - q), yy + q * q, xx + p * p, xy + p * q);
            }
            ((dd / yy).sqrt(), xy / (xx * yy).sqrt())
        })
        .collect();
    let (dd, yy) = a.iter().zip(b).fold((0.0, 0.0), |(d, y), (&p, &q)| (d + (p as f64 - q as f64).powi(2), y + (q as f64).powi(2)));
    let worst_cos = per.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    per.sort_by(|x, y| x.0.total_cmp(&y.0));
    ((dd / yy).sqrt(), per[per.len() / 2].0, per.last().unwrap().0, worst_cos)
}

/// The largest relative difference from the lab's rows (`--against`) that passes: two f32
/// implementations differ by the order of their additions alone (measured in the report).
const TOLERANCE: f64 = 1e-4;

/// `engine vision MMPROJ.gguf PICTURE ..`: an encoder alone, which the file's header says. NemoChonk-Nano's takes several pictures and has
/// flags of its own (`pixtral::command`). Qwen4's: `PICTURE OUT.bin [--max-tokens N] [--runs N] [--against LAB.npy [MORE.npy ...]]`: writes the picture's
/// rows to OUT.bin (u32 nx, u32 ny, then the rows as the prompt reads them, `Marks::rows` of them in f32, little-endian); with
/// --against, compares them with the lab's (lab/qwen4_vision.py embed), the first being the gate: exit status 1 beyond TOLERANCE.
pub fn command(args: &[String]) -> io::Result<()> {
    let number = |name: &str| args.iter().position(|a| a == name).map(|i| args.get(i + 1).and_then(|v| v.parse::<usize>().ok()).unwrap_or_else(|| panic!("{name} needs a number")));
    let against: Vec<&String> = args.iter().skip_while(|a| *a != "--against").skip(1).take_while(|a| !a.starts_with("--")).collect();
    let known = args.get(1).filter(|a| !a.starts_with("--")).map(|file| header(Path::new(file))).transpose()?;
    if known.as_ref().is_some_and(|h| h.kind == Kind::Pixtral) {
        return pixtral::command(args);
    }
    if args.len() < 4 || args[1..4].iter().any(|a| a.starts_with("--")) {
        eprintln!("usage: engine vision MMPROJ.gguf PICTURE OUT.bin [--max-tokens N] [--runs N] [--against LAB.npy [MORE.npy ...]]");
        eprintln!("       {}", pixtral::USAGE);
        std::process::exit(2);
    }
    let Header { kind, width } = known.expect("a picture file");
    let (cap, runs) = (number("--max-tokens").unwrap_or(kind.most()), number("--runs").unwrap_or(1).max(1));
    let gpu = Gpu::new().map_err(io::Error::other)?;
    let mb = |v: Option<(u64, u64)>| v.map_or("unknown".into(), |(_, used)| format!("{:.0} MB", used as f64 / 1e6));
    let before = gpu.vram();
    let t = Instant::now();
    let vision = qwen4_vision::Vision::open(Path::new(&args[1]), &gpu, cap)?;
    println!("projector loaded in {:.2} s on {}, rows of {width}, {:.0} MB of weights in RAM; VRAM in use {} before, {} after", t.elapsed().as_secs_f64(), gpu.name, vision.ram as f64 / 1e6, mb(before), mb(gpu.vram()));
    let t = Instant::now();
    let (grid, held) = kind.hold(&std::fs::read(&args[2])?, cap).ok_or_else(|| io::Error::other(format!("{}: the picture cannot be read", args[2])))?;
    println!("{}: {} x {} tokens, decoded and sized in {:.3} s", args[2], grid[0], grid[1], t.elapsed().as_secs_f64());
    let mut rows = vec![];
    for run in 0..runs {
        let (made, report) = vision.encode_sized(&gpu, &held, grid[0] * 32, grid[1] * 32);
        rows = made.rows;
        let peak = report.peak_vram.map_or("unknown".into(), |v| format!("{:.0} MB", v as f64 / 1e6));
        println!("run {run}: CPU {:.3} s, GPU {:.3} s; VRAM in use at the end {peak}", report.cpu_s, report.gpu_s);
        if !report.profile.is_empty() {
            let all: f64 = report.profile.iter().map(|k| k.1).sum();
            println!("  on the GPU's clock (KEYHOLE_VISION_PROFILE), ms: {}: {:.1}", report.profile.iter().map(|(name, s)| format!("{name} {:.1}", s * 1e3)).collect::<Vec<_>>().join(", "), all * 1e3);
        }
    }
    gpu.wait();
    println!("VRAM in use after the encode {}", mb(gpu.vram()));
    let mut bytes = Vec::with_capacity(8 + rows.len() * 4);
    grid.iter().for_each(|n| bytes.extend((*n as u32).to_le_bytes()));
    bytes.extend(gpu::bytes(&rows));
    std::fs::write(&args[3], bytes)?;
    let mut pass = true;
    for (i, path) in against.iter().enumerate() {
        let (shape, lab) = npy(Path::new(path))?;
        if shape != [rows.len() / width, width] {
            return Err(io::Error::other(format!("{path} holds {shape:?}, the engine {} rows of {width}", rows.len() / width)));
        }
        let (all, median, largest, cos) = compare(&rows, &lab, width);
        println!("against {path}: relative difference {all:.2e} in all, per token median {median:.2e} max {largest:.2e}; cosine min {cos:.6}");
        pass &= i > 0 || all <= TOLERANCE;
    }
    drop(vision);
    gpu.wait();
    println!("VRAM in use with the encoder dropped {}", mb(gpu.vram()));
    if !pass {
        println!("the rows differ from the first file's by more than {TOLERANCE:e}");
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_picture_s_tokens() {
        let (plain, marked) = (Marks { token: 10, behind_a_row: None, end: None }, Marks { token: 10, behind_a_row: Some(12), end: Some(13) });
        assert_eq!(marked.tokens([3, 2]).collect::<Vec<_>>(), [10, 10, 10, 12, 10, 10, 10, 13]);
        assert_eq!(marked.tokens([2, 1]).collect::<Vec<_>>(), [10, 10, 13]);
        assert_eq!(plain.tokens([3, 2]).collect::<Vec<_>>(), [10; 6]);
        for (grid, places) in [([3, 2], 8), ([1, 1], 2), ([1, 55], 110), ([55, 1], 56), ([42, 23], 989)] {
            assert_eq!((marked.tokens(grid).count(), marked.places(grid), marked.rows(grid)), (places, places, places - 1));
            assert_eq!((plain.tokens(grid).count(), plain.places(grid)), (grid[0] * grid[1], plain.rows(grid)));
        }
    }

    /// A PNG of 8-bit RGB (3 channels) or RGBA (4), in stored DEFLATE blocks, rows unfiltered.
    pub(crate) fn png(w: usize, h: usize, channels: usize, pixels: &[u8]) -> Vec<u8> {
        let crc = |b: &[u8]| {
            let mut c = !0u32;
            for &x in b {
                c ^= x as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
                }
            }
            !c
        };
        let raw: Vec<u8> = pixels.chunks_exact(w * channels).flat_map(|row| [&[0u8][..], row].concat()).collect();
        let (mut a, mut b) = (1u32, 0u32);
        raw.iter().for_each(|&x| (a, b) = ((a + x as u32) % 65521, (b + (a + x as u32) % 65521) % 65521));
        let mut z = vec![0x78, 0x01];
        let blocks = raw.chunks(0xffff).count();
        for (k, block) in raw.chunks(0xffff).enumerate() {
            z.push((k + 1 == blocks) as u8); // the last block's flag
            z.extend((block.len() as u16).to_le_bytes());
            z.extend((!(block.len() as u16)).to_le_bytes());
            z.extend(block);
        }
        z.extend((b << 16 | a).to_be_bytes());
        let mut header = (w as u32).to_be_bytes().to_vec();
        header.extend((h as u32).to_be_bytes());
        header.extend([8, if channels == 4 { 6 } else { 2 }, 0, 0, 0]);
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        for (kind, body) in [(&b"IHDR"[..], header), (b"IDAT", z), (b"IEND", vec![])] {
            out.extend((body.len() as u32).to_be_bytes());
            let chunk = [kind, &body].concat();
            out.extend(&chunk);
            out.extend(crc(&chunk).to_be_bytes());
        }
        out
    }

    #[test]
    fn decodes_png_and_drops_alpha() {
        let rgb: Vec<u8> = (0..3 * 2 * 3).map(|i| (i * 29 % 256) as u8).collect();
        assert_eq!(decode(&png(3, 2, 3, &rgb)), Ok((3, 2, rgb.clone())));
        let rgba: Vec<u8> = rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 128]).collect();
        assert_eq!(decode(&png(3, 2, 4, &rgba)), Ok((3, 2, rgb.clone())));
        assert_eq!(decode_rgba(&png(3, 2, 4, &rgba)), Ok((3, 2, rgba)));
        let opaque: Vec<u8> = rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        assert_eq!(decode_rgba(&png(3, 2, 3, &rgb)), Ok((3, 2, opaque)));
        assert!(decode(b"not a picture").is_err());
    }

    #[test]
    fn a_picture_is_known_by_its_file_and_grid() {
        let of = |kind: Kind, grid| kind.identity(7, grid);
        assert_eq!((of(Kind::Qwen, [3, 4]), of(Kind::Qwen, [4, 3])), (7, 7));
        assert!(of(Kind::Pixtral, [3, 4]) != of(Kind::Pixtral, [4, 3]) && of(Kind::Pixtral, [3, 4]) != of(Kind::Pixtral, [3, 5]));
    }

    /// Only the formats clients send reach Windows' decoders: a BMP is decoded, and an icon, which Windows decodes
    /// too (here one that holds a PNG), is refused before any decoder sees it.
    #[test]
    fn only_the_formats_clients_send_are_decoded() {
        let rgb: Vec<u8> = (0..3 * 2 * 3).map(|i| (i * 29 % 256) as u8).collect();
        // A BMP of 24 bits, rows bottom-up in BGR, each padded to four bytes.
        let rows: Vec<u8> = rgb.chunks_exact(9).rev().flat_map(|row| row.chunks_exact(3).flat_map(|p| [p[2], p[1], p[0]]).chain([0, 0, 0])).collect();
        let mut bmp = b"BM".to_vec();
        for v in [54 + rows.len() as u32, 0, 54, 40, 3, 2] {
            bmp.extend(v.to_le_bytes());
        }
        bmp.extend([1, 0, 24, 0]);
        bmp.extend([0u32, rows.len() as u32, 2835, 2835, 0, 0].iter().flat_map(|v| v.to_le_bytes()));
        bmp.extend(&rows);
        assert_eq!(decode(&bmp), Ok((3, 2, rgb.clone())));
        let inner = png(3, 2, 3, &rgb);
        let mut icon = vec![0, 0, 1, 0, 1, 0, 3, 2, 0, 0, 1, 0, 24, 0];
        icon.extend((inner.len() as u32).to_le_bytes());
        icon.extend(22u32.to_le_bytes());
        icon.extend(&inner);
        assert_eq!(decode(&icon), Err("the picture is not a PNG, JPEG, GIF, WebP, BMP or TIFF file".into()));
        assert!(decoded_format(b"RIFF\0\0\0\0WEBPVP8 ") && !decoded_format(b"RIFF\0\0\0\0WAVEfmt ") && decoded_format(b"GIF89a") && decoded_format(b"MM\0*"));
    }

    /// Off Windows a TIFF, which WIC reads, is refused by name: the `image` crate is built without it.
    #[test]
    #[cfg(not(windows))]
    fn tiff_is_refused_off_windows() {
        assert_eq!(decode(b"II*\0\x08\0\0\0"), Err("the picture is a TIFF file: off Windows only PNG, JPEG, GIF, WebP and BMP are decoded".into()));
    }

    /// Off Windows, the formats other than PNG and BMP, written by the crate's own encoders: a GIF (four colours,
    /// so its palette holds them all) and a lossless WebP come back exact, a JPEG within a few values.
    #[test]
    #[cfg(not(windows))]
    fn gif_webp_and_jpeg_are_decoded_off_windows() {
        use image::{codecs, ExtendedColorType, ImageEncoder};
        let (w, h) = (16u32, 8u32);
        let four = [[200u8, 30, 30], [30, 200, 30], [30, 30, 200], [240, 240, 240]];
        let rgb: Vec<u8> = (0..w * h).flat_map(|i| four[((i % w) / 4 + (i / w) / 4) as usize % 4]).collect();
        let rgba: Vec<u8> = rgb.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        let mut gif = vec![];
        codecs::gif::GifEncoder::new(&mut gif).encode(&rgba, w, h, ExtendedColorType::Rgba8).unwrap();
        assert_eq!(decode(&gif), Ok((16, 8, rgb.clone())));
        let mut webp = vec![];
        codecs::webp::WebPEncoder::new_lossless(&mut webp).write_image(&rgb, w, h, ExtendedColorType::Rgb8).unwrap();
        assert_eq!(decode(&webp), Ok((16, 8, rgb.clone())));
        let mut jpeg = vec![];
        codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 100).write_image(&rgb, w, h, ExtendedColorType::Rgb8).unwrap();
        let (jw, jh, got) = decode(&jpeg).unwrap();
        let most = got.iter().zip(&rgb).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!((jw, jh) == (16, 8) && most <= 12, "a JPEG at quality 100 came back {most} values apart at most");
    }

    #[test]
    fn npy_reads_what_numpy_writes() {
        let dir = std::env::temp_dir().join(format!("keyhole-npy-{}", std::process::id()));
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
        let pad = 64 - (10 + header.len() + 1) % 64;
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend(((header.len() + pad + 1) as u16).to_le_bytes());
        b.extend(header.bytes().chain(std::iter::repeat_n(b' ', pad)).chain([b'\n']));
        b.extend(gpu::bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.5]));
        std::fs::write(&dir, &b).unwrap();
        assert_eq!(npy(&dir).unwrap(), (vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5]));
        std::fs::remove_file(&dir).unwrap();
    }

    #[test]
    fn compare_measures_as_the_lab() {
        let b: Vec<f32> = (0..2 * 2048).map(|i| (i as f32 * 0.37).sin()).collect();
        assert_eq!(compare(&b, &b, 2048), (0.0, 0.0, 0.0, 1.0));
        let a: Vec<f32> = b.iter().map(|v| v * 1.01).collect();
        let (all, _, _, cos) = compare(&a, &b, 2048);
        assert!((all - 0.01).abs() < 1e-6 && (cos - 1.0).abs() < 1e-12);
    }
}
