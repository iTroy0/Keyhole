//! The encoder whole, on the small made-up file: a picture's rows are the same bits however the work is cut, whoever computes
//! and whatever goes through the file with it, and what cannot be done is an error that leaves the encoder ready.

use super::*;
use crate::vision::tests::png;
use crate::sources::testfile::dir;

/// A picture of its own for each seed, larger than one colour: a PNG.
fn picture(w: usize, h: usize, seed: usize) -> Vec<u8> {
    png(w, h, 3, &(0..3 * w * h).map(|i| ((i / 97 + seed) * (i % 89 + 3) * 31 % 256) as u8).collect::<Vec<u8>>())
}

fn bits(rows: &[Vec<f32>]) -> Vec<u64> {
    rows.iter().map(|r| hash(r, &[])).collect()
}

#[test]
fn rows_do_not_depend_on_how_the_work_is_cut() {
    let path = dir("pixtral-cut").join("small.gguf");
    tiny::write(&path, 256);
    let files = [picture(56, 28, 1), picture(100, 70, 2), picture(300, 500, 3), picture(1, 90, 4)];
    let gpu = Gpu::of_a_test();
    let mut want = None;
    for on in [None, gpu.as_ref()].into_iter().take(1 + gpu.is_some() as usize) {
        for (slice, round) in [(1024, 64), (256, 64), (1024, 16), (64, 4)] {
            let mut vision = Vision::open(&path, on, 400).unwrap();
            vision.encoder.cut(slice, round);
            let grids = [(56, 28), (100, 70), (300, 500), (1, 90)].map(|(w, h)| vision.grid(w, h));
            assert_eq!((grids, vision.together(&grids)), ([[2, 1], [4, 3], [11, 18], [1, 4]], 4));
            let pictures: Vec<_> = grids.iter().copied().zip(files.iter().map(|f| &f[..])).collect();
            let (all, _) = vision.encode(on, &pictures).unwrap();
            assert_eq!(all.iter().map(Vec::len).collect::<Vec<_>>(), [2, 14, 215, 7].map(|rows| 256 * rows));
            let alone: Vec<Vec<f32>> = pictures.iter().map(|p| vision.encode(on, &[*p]).unwrap().0.remove(0)).collect();
            assert_eq!(bits(&all), bits(&alone), "together and alone, slices of {slice}, rounds of {round}");
            assert_eq!(*want.get_or_insert(bits(&all)), bits(&all), "slices of {slice}, rounds of {round}, on a card: {}", on.is_some());
            // The breaks: behind every line but the last, the file's own row.
            let breaks: Vec<usize> = (0..14).filter(|r| all[1][256 * r..][..256] == vision.encoder.row_break[..]).collect();
            assert_eq!(breaks, [4, 9]);
            assert!(all.iter().flatten().all(|v| v.is_finite()) && all[1][0] != all[1][256]);
        }
    }
}

/// The rows by a second writing of the whole encoder, in 64 bits and from the formulas alone: of pictures that go through the file
/// together, one token, the thinnest strips either way, and a width that is a multiple of nothing.
#[test]
fn the_steps_make_the_encoder() {
    let path = dir("pixtral-whole").join("small.gguf");
    tiny::write(&path, 128);
    let sizes = [(90, 60), (28, 28), (1, 4000), (4000, 1), (333, 17)];
    let files: Vec<Vec<u8>> = sizes.iter().map(|&(w, h)| picture(w, h, 9)).collect();
    let mut vision = Vision::open(&path, None, 135).unwrap();
    let grids = sizes.map(|(w, h)| vision.grid(w, h));
    assert_eq!((grids, vision.together(&grids)), ([[4, 3], [1, 1], [1, 55], [55, 1], [12, 1]], 5));
    let pictures: Vec<_> = grids.iter().copied().zip(files.iter().map(|f| &f[..])).collect();
    let mut all_pixels = vec![];
    let (rows, _) = vision.encode_watched(None, &pictures, &mut |what, _, v| if what == "pixels" { all_pixels.push(v.to_vec()) }).unwrap();
    if let Some(gpu) = Gpu::of_a_test() {
        let card = Vision::open(&path, Some(&gpu), 135).unwrap().encode(Some(&gpu), &pictures).unwrap().0;
        assert_eq!(bits(&card), bits(&rows));
    }

    let g = crate::gguf::read(&path).unwrap();
    let raw = std::fs::read(&path).unwrap();
    let tensor = |name: &str| -> Vec<f64> {
        let t = &g.tensors[name];
        let bytes = &raw[t.offset as usize..][..t.bytes()];
        match t.typ {
            crate::gguf::F32 => bytes.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).collect(),
            _ => bytes.chunks(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64).collect(),
        }
    };
    let times = |name: &str, x: &[f64], cols: usize| -> Vec<f64> { x.chunks(cols).flat_map(|x| tensor(name).chunks(cols).map(|w| w.iter().zip(x).map(|(w, x)| w * x).sum()).collect::<Vec<f64>>()).collect() };
    let norm = |x: &[f64], name: &str| -> Vec<f64> {
        let w = tensor(name);
        x.chunks(64).flat_map(|x| {
            let f = (x.iter().map(|x| x * x).sum::<f64>() / 64.0 + 1e-5).sqrt();
            x.iter().zip(&w).map(|(x, w)| x / f * w).collect::<Vec<f64>>()
        }).collect()
    };
    for ((pixels, rows), [nx, ny]) in all_pixels.iter().zip(&rows).zip(grids) {
        let (gw, n) = (2 * nx, 4 * nx * ny);
        let mut patches = vec![];
        for p in 0..n {
            for c in 0..3 {
                for y in 0..14 {
                    (0..14).for_each(|x| patches.push(pixels[((p / gw * 14 + y) * gw * 14 + p % gw * 14 + x) * 3 + c] as f64));
                }
            }
        }
        let mut x = norm(&times("v.patch_embd.weight", &patches, 588), "v.pre_ln.weight");
        for b in 0..3 {
            let t = |name: &str| format!("v.blk.{b}.{name}.weight");
            let y = norm(&x, &t("ln1"));
            let turned = |v: Vec<f64>| -> Vec<f64> {
                (0..v.len()).map(|i| {
                    let (p, e) = (i / 64, i % 16);
                    let (place, j) = if e < 8 { (p / gw, e / 2) } else { (p % gw, (e - 8) / 2) };
                    let angle = place as f64 * 10000f64.powf(-((4 * j + if e < 8 { 0 } else { 2 }) as f64) / 16.0);
                    if e % 2 == 0 { v[i] * angle.cos() - v[i + 1] * angle.sin() } else { v[i - 1] * angle.sin() + v[i] * angle.cos() }
                }).collect()
            };
            let (q, k, v) = (turned(times(&t("attn_q"), &y, 64)), turned(times(&t("attn_k"), &y, 64)), times(&t("attn_v"), &y, 64));
            let mut a = vec![0f64; n * 64];
            for p in 0..n {
                for h in 0..4 {
                    let of = |v: &[f64], p: usize| v[p * 64 + 16 * h..][..16].to_vec();
                    let e: Vec<f64> = (0..n).map(|j| (of(&q, p).iter().zip(of(&k, j)).map(|(q, k)| q * k).sum::<f64>() / 4.0).exp()).collect();
                    let all: f64 = e.iter().sum();
                    (0..n).for_each(|j| of(&v, j).iter().enumerate().for_each(|(i, v)| a[p * 64 + 16 * h + i] += e[j] / all * v));
                }
            }
            x.iter_mut().zip(times(&t("attn_out"), &a, 64)).for_each(|(x, u)| *x += u);
            let y = norm(&x, &t("ln2"));
            let middle: Vec<f64> = times(&t("ffn_gate"), &y, 64).iter().zip(times(&t("ffn_up"), &y, 64)).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            x.iter_mut().zip(times(&t("ffn_down"), &middle, 128)).for_each(|(x, u)| *x += u);
        }
        let y = norm(&x, "mm.input_norm.weight");
        let mut merged = vec![];
        for t in 0..n / 4 {
            let corner = t / (gw / 2) * 2 * gw + t % (gw / 2) * 2;
            for c in 0..64 {
                merged.extend([corner, corner + 1, corner + gw, corner + gw + 1].map(|p| y[p * 64 + c]));
            }
        }
        let e = times("mm.1.weight", &times("mm.patch_merger.weight", &merged, 256), 64);
        let bent: Vec<f64> = e.iter().map(|&v| kernels::gelu(v as f32) as f64).collect();
        let want: Vec<f32> = times("mm.2.weight", &bent, 128).iter().map(|&v| v as f32).collect();
        let got: Vec<f32> = rows.chunks((nx + 1) * 128).flat_map(|line| &line[..nx * 128]).copied().collect();
        let (all, ..) = compare(&got, &want, 128);
        assert!(got.len() == want.len() && all < 5e-6, "{nx} x {ny} tokens: {all:e}");
    }
}

/// A file that ends before its weights do, memory that is not there, a picture that is none: each an error in words, and the next
/// picture is read as if nothing had been.
#[test]
fn what_fails_leaves_the_encoder_ready() {
    let path = dir("pixtral-fails").join("small.gguf");
    tiny::write(&path, 64);
    let whole = std::fs::read(&path).unwrap();
    let (_, layout) = header(&path).unwrap();
    let file = picture(56, 56, 5);
    let gpu = Gpu::of_a_test();
    for on in [None, gpu.as_ref()].into_iter().take(1 + gpu.is_some() as usize) {
        let mut vision = Vision::open(&path, on, 16).unwrap();
        let want = bits(&vision.encode(on, &[([2, 2], &file)]).unwrap().0);
        for (pictures, says) in [
            (vec![([2, 2], &b"no picture"[..])], "not a PNG"),
            (vec![([2, 3], &file[..])], "is not one of"),
            (vec![([4, 4], &file[..]), ([2, 2], &file[..])], "do not go through"),
            (vec![], "do not go through"),
        ] {
            let e = vision.encode(on, &pictures).map(|_| ()).unwrap_err().to_string();
            assert!(e.contains(says), "{e}");
        }
        // The read fails in the first block, in the second, with the first one's work under way, and in the last matrix.
        for end in [layout.blocks[0] + 100, layout.blocks[1] + 5000, whole.len() as u64 - 1000] {
            std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(end).unwrap();
            let e = vision.encode(on, &[([2, 2], &file)]).map(|_| ()).unwrap_err();
            assert!(e.kind() == io::ErrorKind::UnexpectedEof && e.to_string().contains("small.gguf"), "{e}");
            std::fs::write(&path, &whole).unwrap();
            assert_eq!(bits(&vision.encode(on, &[([2, 2], &file)]).unwrap().0), want);
        }
    }
}

#[test]
fn a_file_that_does_not_fit_is_refused_by_its_header() {
    let path = dir("pixtral-header").join("small.gguf");
    for (key, v, says) in [
        ("clip.vision.embedding_length", 96, "sizes are not ones"),
        ("clip.vision.attention.head_count", 16, "sizes are not ones"),
        ("clip.vision.patch_size", 16, "patches of 14"),
        ("clip.vision.preproc_image_size", 4_294_967_292, "sizes are not ones"), // a table of 20 GB
        ("clip.vision.feed_forward_length", 192, "ffn_gate.weight is BF16 [64, 128], where the encoder reads BF16 [64, 192]"),
        ("clip.vision.block_count", 4, "no tensor v.blk.3.ln1.weight"),
    ] {
        tiny::write_with(&path, 64, &[(key, v)]);
        let e = header(&path).map(|_| ()).unwrap_err().to_string();
        assert!(e.contains(says) && e.contains("small.gguf"), "{e}");
    }
    tiny::write(&path, 64);
    let (sizes, layout) = header(&path).unwrap();
    assert_eq!((sizes.blocks, sizes.mean[2], layout.block_bytes), (3, 0.40821072, 4 * 2 * 64 * 64 + 3 * 2 * 64 * 128 + 2 * 4 * 64));
    assert!(layout.blocks[2] < layout.blocks[1], "the blocks do not stand in their order in the file");
}

#[test]
fn pictures_that_go_together() {
    let path = dir("pixtral-together").join("small.gguf");
    tiny::write(&path, 64);
    let vision = Vision::open(&path, None, 100).unwrap();
    assert_eq!(vision.together(&[[5, 10], [10, 5], [1, 1]]), 2);
    assert_eq!(vision.together(&[[10, 10], [1, 1]]), 1);
    assert_eq!((vision.together(&[[1, 1]; 7]), vision.together(&[])), (7, 0));
}
