//! Pass 95b's R2, by hand: PIXL's demosaics and two AHD baselines on the
//! mosaics a research script writes, so the script
//! scores every algorithm the same way. Test-only: nothing here ships.
//!
//! `PIXL_R2` names a directory holding `manifest.json`
//! (`[{ "name", "width", "height", "cfa" }]`, `cfa` the tile row by row in
//! `R`/`G`/`B`, 4 letters for a Bayer phase or 36 for an X-Trans cell) and
//! each `<name>.mosaic.f32` (little-endian, `width × height`, 0..1). Each
//! algorithm that takes the layout writes `<name>.<algorithm>.f32` (RGB
//! interleaved) beside it, and `engine_times.json` the times, with the cost
//! of each at 24 MP.
//!
//! **"ahd"** is ported from LightCraft's `crates/raw/src/demosaic/ahd.rs` at
//! 5cee0c08d00245a0660d3de3ced6d7e18528a667 (the white balance applied
//! before it, as theirs is; no median refinement there). Portions derived
//! from storytold/lightcraft (MIT), Copyright (c) 2026 ArtCraft Team and the
//! LightCraft contributors:
//!
//! > Permission is hereby granted, free of charge, to any person obtaining a
//! > copy of this software and associated documentation files (the
//! > "Software"), to deal in the Software without restriction, including
//! > without limitation the rights to use, copy, modify, merge, publish,
//! > distribute, sublicense, and/or sell copies of the Software, and to
//! > permit persons to whom the Software is furnished to do so, subject to
//! > the following conditions: The above copyright notice and this
//! > permission notice shall be included in all copies or substantial
//! > portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
//! > WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
//! > THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
//! > NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
//! > LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
//! > OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
//! > WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//!
//! **"ahd_median"** adds the artifact reduction of K. Hirakawa and T. W.
//! Parks, "Adaptive homogeneity-directed demosaicing algorithm", IEEE Trans.
//! Image Processing 14(3), 2005, written from the paper: three passes of a
//! 3 × 3 median on R − G and B − G, each photosite keeping its own sample.

use super::{Cfa, Layout, bilinear, demosaic};
use crate::cancel::Cancel;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// sRGB's primaries to XYZ, each row over D65's own XYZ, so white is
/// `(1, 1, 1)`: Kodak is sRGB, and Markesteijn judges homogeneity in CIELAB.
const SRGB_TO_XYZ_D65: [[f32; 3]; 3] = [
    [0.4124 / 0.95047, 0.3576 / 0.95047, 0.1805 / 0.95047],
    [0.2126, 0.7152, 0.0722],
    [0.0193 / 1.08883, 0.1192 / 1.08883, 0.9505 / 1.08883],
];

const THREADS: usize = 8;

fn cfa_of(letters: &str) -> Cfa {
    let colours: Vec<u8> = letters
        .bytes()
        .map(|b| match b {
            b'R' => 0,
            b'G' => 1,
            b'B' => 2,
            other => panic!("cfa letter {}", other as char),
        })
        .collect();
    let side = if colours.len() == 4 { 2 } else { 6 };
    Cfa::new(side, side, colours).expect("a red/green/blue tile")
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn write_f32(path: &Path, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// The algorithms that take this layout, each run on the mosaic.
fn algorithms(layout: Layout) -> &'static [&'static str] {
    match layout {
        Layout::Bayer => &["bilinear", "ppg", "ahd", "ahd_median"],
        Layout::XTrans => &["bilinear", "markesteijn"],
    }
}

fn run(name: &str, mosaic: &[f32], w: usize, h: usize, cfa: &Cfa) -> Vec<f32> {
    match name {
        "bilinear" => bilinear(mosaic, w, h, cfa, 3, THREADS),
        "ppg" | "markesteijn" => demosaic(
            mosaic,
            w,
            h,
            cfa,
            SRGB_TO_XYZ_D65,
            super::Bayer::Ppg,
            THREADS,
            Cancel::NONE,
        )
        .unwrap(),
        "ahd" => ahd(mosaic, w, h, cfa, THREADS),
        "ahd_median" => {
            let mut rgb = ahd(mosaic, w, h, cfa, THREADS);
            median_refine(&mut rgb, w, h, cfa, 3);
            rgb
        }
        other => panic!("no algorithm {other}"),
    }
}

#[test]
#[ignore = "R2, by hand: PIXL_R2 names the mosaics demosaic_r2.py wrote"]
fn r2_engine_demosaics() {
    let dir = PathBuf::from(std::env::var("PIXL_R2").expect("PIXL_R2: the mosaics' directory"));
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let mut times = serde_json::Map::new();
    for entry in manifest.as_array().unwrap() {
        let name = entry["name"].as_str().unwrap();
        let (w, h) = (
            entry["width"].as_u64().unwrap() as usize,
            entry["height"].as_u64().unwrap() as usize,
        );
        let cfa = cfa_of(entry["cfa"].as_str().unwrap());
        let mosaic = read_f32(&dir.join(format!("{name}.mosaic.f32")));
        assert_eq!(mosaic.len(), w * h, "{name}");
        for algo in algorithms(cfa.layout().expect("a Bayer or X-Trans tile")) {
            let start = Instant::now();
            let rgb = run(algo, &mosaic, w, h, &cfa);
            let ms = start.elapsed().as_secs_f64() * 1e3;
            write_f32(&dir.join(format!("{name}.{algo}.f32")), &rgb);
            times.insert(format!("{name}.{algo}"), serde_json::json!(ms));
        }
    }
    // The cost at 24 MP: the first entry of each layout tiled by reflection
    // to 6000 × 3996 (a multiple of 6), a warm-up dropped, the median of 3.
    let mut big = serde_json::Map::new();
    for layout in [Layout::Bayer, Layout::XTrans] {
        let Some(entry) = manifest
            .as_array()
            .unwrap()
            .iter()
            .find(|e| cfa_of(e["cfa"].as_str().unwrap()).layout() == Some(layout))
        else {
            continue;
        };
        let (sw, sh) = (
            entry["width"].as_u64().unwrap() as usize,
            entry["height"].as_u64().unwrap() as usize,
        );
        let cfa = cfa_of(entry["cfa"].as_str().unwrap());
        let source = read_f32(&dir.join(format!("{}.mosaic.f32", entry["name"].as_str().unwrap())));
        let (w, h) = (6000, 3996);
        // The source repeated in whole CFA periods (6), so the pattern holds
        // at every seam (the seams' content jumps; this is a timing only).
        let (pw, ph) = (sw / 6 * 6, sh / 6 * 6);
        let mosaic: Vec<f32> = (0..h)
            .flat_map(|y| {
                let source = &source;
                (0..w).map(move |x| source[(y % ph) * sw + x % pw])
            })
            .collect();
        for algo in algorithms(layout) {
            let _ = run(algo, &mosaic, w, h, &cfa);
            let mut ms: Vec<f64> = (0..3)
                .map(|_| {
                    let start = Instant::now();
                    let _ = run(algo, &mosaic, w, h, &cfa);
                    start.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            big.insert(format!("{layout:?}.{algo}"), serde_json::json!(ms[1]));
            eprintln!(
                "24 MP {layout:?} {algo}: {:.0} ms ({THREADS} threads)",
                ms[1]
            );
        }
    }
    let out = serde_json::json!({ "threads": THREADS, "per_image_ms": times, "at_24mp_ms": big });
    std::fs::write(
        dir.join("engine_times.json"),
        serde_json::to_string_pretty(&out).unwrap(),
    )
    .unwrap();
}

// --- AHD, ported from LightCraft (see the module's header) ---------------

const TILE: usize = 128;
const MARGIN: usize = 6;

/// Mirror reflection that keeps the CFA's parity: −k → k, n−1+k → n−1−k.
fn reflect(i: isize, n: usize) -> usize {
    if i >= 0 && (i as usize) < n {
        return i as usize;
    }
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut i = i.rem_euclid(period);
    if i >= n {
        i = period - i;
    }
    i as usize
}

/// One AHD tile's result: its origin, its size, and its pixels.
type AhdTile = (usize, usize, usize, usize, Vec<[f32; 3]>);

/// AHD over `TILE`-square tiles with a `MARGIN`, the tiles split among
/// `threads` scoped threads; each pixel depends on the mosaic alone.
fn ahd(mosaic: &[f32], w: usize, h: usize, cfa: &Cfa, threads: usize) -> Vec<f32> {
    let tiles: Vec<(usize, usize)> = (0..h.div_ceil(TILE))
        .flat_map(|ty| (0..w.div_ceil(TILE)).map(move |tx| (tx * TILE, ty * TILE)))
        .collect();
    let per = tiles.len().div_ceil(threads.max(1));
    let done: Vec<Vec<AhdTile>> = std::thread::scope(|s| {
        let handles: Vec<_> = tiles
            .chunks(per.max(1))
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(x0, y0)| {
                            let (tw, th) = (TILE.min(w - x0), TILE.min(h - y0));
                            (x0, y0, tw, th, ahd_tile(mosaic, w, h, cfa, x0, y0, tw, th))
                        })
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let mut out = vec![0f32; w * h * 3];
    for (x0, y0, tw, th, px) in done.into_iter().flatten() {
        for y in 0..th {
            for x in 0..tw {
                let o = 3 * ((y0 + y) * w + x0 + x);
                out[o..o + 3].copy_from_slice(&px[y * tw + x]);
            }
        }
    }
    out
}

/// Linear RGB, read as sRGB/D65 for the homogeneity metric only, to CIELAB.
fn lab(p: [f32; 3]) -> [f32; 3] {
    let x = (0.4124 * p[0] + 0.3576 * p[1] + 0.1805 * p[2]) / 0.95047;
    let y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let z = (0.0193 * p[0] + 0.1192 * p[1] + 0.9505 * p[2]) / 1.08883;
    let f = |t: f32| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[expect(clippy::too_many_arguments)]
fn ahd_tile(
    m: &[f32],
    w: usize,
    h: usize,
    cfa: &Cfa,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<[f32; 3]> {
    let (bw, bh) = (tw + 2 * MARGIN, th + 2 * MARGIN);
    let n = bw * bh;
    let (ox, oy) = (x0 as isize - MARGIN as isize, y0 as isize - MARGIN as isize);
    let mut mos = vec![0f32; n];
    let mut col = vec![0u8; n];
    for y in 0..bh {
        for x in 0..bw {
            let (sx, sy) = (reflect(ox + x as isize, w), reflect(oy + y as isize, h));
            mos[y * bw + x] = m[sy * w + sx];
            col[y * bw + x] = cfa.colour(sy, sx) as u8;
        }
    }
    let cl = |x: isize, y: isize| -> usize {
        y.clamp(0, bh as isize - 1) as usize * bw + x.clamp(0, bw as isize - 1) as usize
    };
    // 1. Directional greens.
    let mut gh = vec![0f32; n];
    let mut gv = vec![0f32; n];
    for y in 0..bh as isize {
        for x in 0..bw as isize {
            let i = cl(x, y);
            let c = mos[i];
            if col[i] == 1 {
                gh[i] = c;
                gv[i] = c;
                continue;
            }
            let (l, r) = (mos[cl(x - 1, y)], mos[cl(x + 1, y)]);
            let est = (l + r) * 0.5 + (2.0 * c - mos[cl(x - 2, y)] - mos[cl(x + 2, y)]) * 0.25;
            gh[i] = est.clamp(l.min(r), l.max(r));
            let (u, d) = (mos[cl(x, y - 1)], mos[cl(x, y + 1)]);
            let est = (u + d) * 0.5 + (2.0 * c - mos[cl(x, y - 2)] - mos[cl(x, y + 2)]) * 0.25;
            gv[i] = est.clamp(u.min(d), u.max(d));
        }
    }
    // 2. Each candidate completed by colour differences.
    let complete = |g: &[f32]| -> Vec<[f32; 3]> {
        let mut rgb = vec![[0f32; 3]; n];
        for y in 0..bh as isize {
            for x in 0..bw as isize {
                let i = cl(x, y);
                let own = col[i] as usize;
                let d = |dx: isize, dy: isize| {
                    let j = cl(x + dx, y + dy);
                    mos[j] - g[j]
                };
                let p = &mut rgb[i];
                p[1] = g[i];
                if own == 1 {
                    let ch = col[cl(x + 1, y)] as usize;
                    let cv = col[cl(x, y + 1)] as usize;
                    p[ch] = g[i] + (d(-1, 0) + d(1, 0)) * 0.5;
                    p[cv] = g[i] + (d(0, -1) + d(0, 1)) * 0.5;
                } else {
                    p[own] = mos[i];
                    p[2 - own] = g[i] + (d(-1, -1) + d(1, -1) + d(-1, 1) + d(1, 1)) * 0.25;
                }
            }
        }
        rgb
    };
    let rh = complete(&gh);
    let rv = complete(&gv);
    // 3. CIELAB and homogeneity.
    let lh: Vec<[f32; 3]> = rh.iter().map(|&p| lab(p)).collect();
    let lv: Vec<[f32; 3]> = rv.iter().map(|&p| lab(p)).collect();
    let dl = |a: &[f32; 3], b: &[f32; 3]| (a[0] - b[0]).abs();
    let dc = |a: &[f32; 3], b: &[f32; 3]| (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
    let mut hh = vec![0u8; n];
    let mut hv = vec![0u8; n];
    for y in 1..bh as isize - 1 {
        for x in 1..bw as isize - 1 {
            let i = cl(x, y);
            let (l, r, u, d) = (cl(x - 1, y), cl(x + 1, y), cl(x, y - 1), cl(x, y + 1));
            let eps_l = dl(&lh[i], &lh[l])
                .max(dl(&lh[i], &lh[r]))
                .min(dl(&lv[i], &lv[u]).max(dl(&lv[i], &lv[d])));
            let eps_c = dc(&lh[i], &lh[l])
                .max(dc(&lh[i], &lh[r]))
                .min(dc(&lv[i], &lv[u]).max(dc(&lv[i], &lv[d])));
            let (mut ch, mut cv) = (0, 0);
            for j in [l, r, u, d] {
                if dl(&lh[i], &lh[j]) <= eps_l && dc(&lh[i], &lh[j]) <= eps_c {
                    ch += 1;
                }
                if dl(&lv[i], &lv[j]) <= eps_l && dc(&lv[i], &lv[j]) <= eps_c {
                    cv += 1;
                }
            }
            hh[i] = ch;
            hv[i] = cv;
        }
    }
    // 4. The more homogeneous candidate over 3 × 3, the mean on a tie.
    let mut out = Vec::with_capacity(tw * th);
    for y in MARGIN..MARGIN + th {
        for x in MARGIN..MARGIN + tw {
            let (mut sh, mut sv) = (0u32, 0u32);
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let j = cl(x as isize + dx, y as isize + dy);
                    sh += hh[j] as u32;
                    sv += hv[j] as u32;
                }
            }
            let i = y * bw + x;
            out.push(if sh > sv {
                rh[i]
            } else if sv > sh {
                rv[i]
            } else {
                [
                    (rh[i][0] + rv[i][0]) * 0.5,
                    (rh[i][1] + rv[i][1]) * 0.5,
                    (rh[i][2] + rv[i][2]) * 0.5,
                ]
            });
        }
    }
    out
}

// --- Hirakawa & Parks's artifact reduction, from the paper ------------------

/// `passes` of a 3 × 3 median on R − G and B − G (reflected at the edges);
/// a photosite keeps its own sample and takes the other two from it and the
/// medians.
fn median_refine(rgb: &mut [f32], w: usize, h: usize, cfa: &Cfa, passes: usize) {
    for _ in 0..passes {
        let rg: Vec<f32> = rgb.as_chunks::<3>().0.iter().map(|p| p[0] - p[1]).collect();
        let bg: Vec<f32> = rgb.as_chunks::<3>().0.iter().map(|p| p[2] - p[1]).collect();
        let med = |plane: &[f32], x: usize, y: usize| {
            let mut v = [0f32; 9];
            let mut k = 0;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    v[k] = plane[reflect(y as isize + dy, h) * w + reflect(x as isize + dx, w)];
                    k += 1;
                }
            }
            v.sort_by(f32::total_cmp);
            v[4]
        };
        for y in 0..h {
            for x in 0..w {
                let (mrg, mbg) = (med(&rg, x, y), med(&bg, x, y));
                let p = &mut rgb[3 * (y * w + x)..3 * (y * w + x) + 3];
                match cfa.colour(y, x) {
                    0 => {
                        p[1] = p[0] - mrg;
                        p[2] = p[1] + mbg;
                    }
                    2 => {
                        p[1] = p[2] - mbg;
                        p[0] = p[1] + mrg;
                    }
                    _ => {
                        p[0] = p[1] + mrg;
                        p[2] = p[1] + mbg;
                    }
                }
            }
        }
    }
}

#[test]
fn both_ahds_keep_a_flat_colour_and_every_photosite() {
    for letters in ["RGGB", "GRBG", "GBRG", "BGGR"] {
        let cfa = cfa_of(letters);
        let (w, h) = (300, 270);
        let colour = [0.6f32, 0.3, 0.15];
        let flat: Vec<f32> = (0..w * h)
            .map(|i| colour[cfa.colour(i / w, i % w)])
            .collect();
        for algo in ["ahd", "ahd_median"] {
            let rgb = run(algo, &flat, w, h, &cfa);
            for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
                for c in 0..3 {
                    assert!(
                        (p[c] - colour[c]).abs() < 1e-6,
                        "{letters} {algo} at {i}: {p:?}"
                    );
                }
            }
        }
        let ramp: Vec<f32> = (0..w * h)
            .map(|i| ((i % w) as f32 * 0.003 + (i / w) as f32 * 0.001) % 1.0)
            .collect();
        for algo in ["ahd", "ahd_median"] {
            let rgb = run(algo, &ramp, w, h, &cfa);
            for i in 0..w * h {
                assert_eq!(
                    rgb[3 * i + cfa.colour(i / w, i % w)],
                    ramp[i],
                    "{letters} {algo} at {i}"
                );
            }
        }
    }
}

/// Pass 95's rest: the engine's learned demosaic
/// ([`crate::raw::demosaic_model::Learned`], its phase alignment, mirrored
/// margin, frame-anchored 512² tiles and sRGB curve) on R2's Kodak
/// mosaics, against `demosaic_r2.py`'s own demosaicnet run (one window,
/// reflected to the phase) on the same mosaic. Writes
/// `<name>.demosaicnet_engine.f32` (sRGB, as the others) for the script to
/// score, and prints the largest and mean difference from the harness's
/// `<name>.demosaicnet.f32` per layout. With `PIXL_R2_SCALES` (`2.2,4`),
/// the Bayer mosaics read ÷ each factor and the answer × it (scale-to-fit
/// as the sofa's frame met it), written as `demosaicnet_engine_k<k>` (the
/// point as `p`). The bar (2026-10-07): CPSNR within 0.05 dB of the harness's 42.07 and 40.33.
#[cfg(feature = "enhance")]
#[test]
#[ignore = "R2, by hand: PIXL_R2 names the mosaics demosaic_r2.py wrote"]
fn r2_engine_demosaicnet_is_the_harness() {
    use crate::raw::demosaic_model::{DemosaicModel, Learned, RawCfa};
    let dir = PathBuf::from(std::env::var("PIXL_R2").expect("PIXL_R2: the mosaics' directory"));
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/models");
    let runtime = [
        "libonnxruntime.so",
        "libonnxruntime.dylib",
        "onnxruntime.dll",
    ]
    .iter()
    .map(|n| models.join("onnxruntime/lib").join(n))
    .find(|p| p.exists())
    .expect("ONNX Runtime: run tests/models/fetch.sh");
    let model = |cfa: RawCfa| DemosaicModel {
        model: crate::ai::ModelRef::Onnx(crate::ai::OnnxModel {
            model_path: models
                .join(match cfa {
                    RawCfa::Bayer => "demosaicnet_bayer.onnx",
                    RawCfa::XTrans => "demosaicnet_xtrans.onnx",
                })
                .to_string_lossy()
                .into_owned(),
            runtime_library: runtime.to_string_lossy().into_owned(),
            provider: crate::request::ExecutionProvider::Cpu,
            session: crate::ai::SessionSpec {
                threads: THREADS as u32,
                optimisation: crate::ai::GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        }),
        cfa,
        input: "mosaic".into(),
        output: "rgb".into(),
        tiling: match cfa {
            RawCfa::Bayer => crate::ai::ModelInput::Fixed {
                width: 512,
                height: 512,
                overlap: 32,
            },
            RawCfa::XTrans => crate::ai::ModelInput::Fixed {
                width: 516,
                height: 516,
                overlap: 36,
            },
        },
        encoding: crate::raw::demosaic_model::MosaicEncoding::Demosaicnet,
        noise: crate::raw::demosaic_model::DemosaicNoise::None,
    };
    let encode = |v: f32| {
        if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    };
    let decode = |e: f32| {
        if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    };
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    // `PIXL_R2_SCALES`: the factors the mosaic is multiplied by (1 unless
    // stated: the engine as it runs).
    let scales: Vec<f32> = std::env::var("PIXL_R2_SCALES")
        .unwrap_or_else(|_| "1".into())
        .split(',')
        .map(|k| k.trim().parse().expect("PIXL_R2_SCALES: numbers"))
        .collect();
    let mut worst = std::collections::BTreeMap::<String, (f32, f64, usize)>::new();
    for entry in manifest.as_array().unwrap() {
        if entry["set"] != "kodak" {
            continue;
        }
        let name = entry["name"].as_str().unwrap();
        let (w, h) = (
            entry["width"].as_u64().unwrap() as usize,
            entry["height"].as_u64().unwrap() as usize,
        );
        let cfa = cfa_of(entry["cfa"].as_str().unwrap());
        let layout = cfa.layout().expect("a Bayer or X-Trans tile");
        let dm = model(RawCfa::of(layout));
        // The mosaic is sRGB; the engine's is linear, encoded on the way in.
        let linear: Vec<f32> = read_f32(&dir.join(format!("{name}.mosaic.f32")))
            .into_iter()
            .map(decode)
            .collect();
        let harness = read_f32(&dir.join(format!("{name}.demosaicnet.f32")));
        for &k in &scales {
            // Scale-to-fit's sensitivity (bar (a), as
            // corrected): the model reads the mosaic ÷ `k` (darker, as the
            // sofa's frame was read ÷ 2.2) and its answer is multiplied by
            // `k`. Bayer only: the bar is Bayer's.
            if k != 1.0 && layout != Layout::Bayer {
                continue;
            }
            let rows = |y: usize, n: usize| {
                Ok::<_, crate::error::PixlError>(linear[y * w..(y + n) * w].to_vec())
            };
            let mut learned = Learned::open(
                &dm,
                Box::new(rows),
                w,
                h,
                &cfa,
                k,
                None,
                "raw.demosaic",
                crate::ai::session::Sessions::NONE,
                Cancel::NONE,
            )
            .unwrap();
            let mut rgb = Vec::with_capacity(w * h * 3);
            for y in 0..h {
                rgb.extend(
                    learned
                        .row(y, Cancel::NONE)
                        .unwrap()
                        .iter()
                        .map(|&v| encode(v)),
                );
            }
            let algo = if k == 1.0 {
                "demosaicnet_engine".to_string()
            } else {
                format!("demosaicnet_engine_k{}", k.to_string().replace('.', "p"))
            };
            write_f32(&dir.join(format!("{name}.{algo}.f32")), &rgb);
            let e = worst
                .entry(format!("{layout:?} {algo}"))
                .or_insert((0.0, 0.0, 0));
            for (a, b) in rgb.iter().zip(&harness) {
                e.0 = e.0.max((a - b).abs());
                e.1 += f64::from((a - b).abs());
                e.2 += 1;
            }
        }
    }
    for (layout, (max, sum, n)) in worst {
        eprintln!(
            "{layout}: the engine against the harness, sRGB 0..1: max |Δ| {max:.5}, mean {:.6} over {n} samples",
            sum / n as f64
        );
    }
}

/// Pass 107b's bar: the shipped AHD ([`super::ahd`], `SceneDemosaic::Ahd`)
/// given sRGB's matrix and D65 (R2's own CIELAB) on R2's 96 Kodak Bayer
/// mosaics, against R2's `<name>.ahd_median.f32` (40.06 / 40.03 / 40.04 /
/// 40.00 dB at RGGB / GRBG / GBRG / BGGR): bit for bit, so its CPSNR is
/// R2's. A mosaic that differs is written as `<name>.ahd_engine.f32` for
/// `demosaic_r2.py score`. Then the cost at 24 MP, as R2 timed it (the
/// first RGGB mosaic repeated to 6000 × 3996, a warm-up dropped, the median
/// of 3, 8 threads), beside PPG's in the same run.
#[test]
#[ignore = "Pass 107b, by hand: PIXL_R2 names R2's Kodak mosaics and its ahd_median outputs"]
fn r2_ahd_is_the_reference() {
    use super::Bayer;
    use super::ahd::LabFrom;
    let lab = LabFrom {
        m: [
            [0.4124, 0.3576, 0.1805],
            [0.2126, 0.7152, 0.0722],
            [0.0193, 0.1192, 0.9505],
        ],
        white: [0.95047, 1.0, 1.08883],
    };
    let dir = PathBuf::from(std::env::var("PIXL_R2").expect("PIXL_R2: the mosaics' directory"));
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let kodak: Vec<&serde_json::Value> = manifest
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["set"] == "kodak" && e["layout"] == "bayer")
        .collect();
    let run = |mosaic: &[f32], w: usize, h: usize, cfa: &Cfa, bayer: Bayer| {
        demosaic(
            mosaic,
            w,
            h,
            cfa,
            SRGB_TO_XYZ_D65,
            bayer,
            THREADS,
            Cancel::NONE,
        )
        .unwrap()
    };
    // Per phase: mosaics, mosaics not bit-identical, samples differing,
    // the largest difference.
    let mut phases = std::collections::BTreeMap::<String, (usize, usize, usize, f32)>::new();
    for e in &kodak {
        let name = e["name"].as_str().unwrap();
        let (w, h) = (
            e["width"].as_u64().unwrap() as usize,
            e["height"].as_u64().unwrap() as usize,
        );
        let letters = e["cfa"].as_str().unwrap();
        let cfa = cfa_of(letters);
        let mosaic = read_f32(&dir.join(format!("{name}.mosaic.f32")));
        let reference = read_f32(&dir.join(format!("{name}.ahd_median.f32")));
        let ours = run(&mosaic, w, h, &cfa, Bayer::Ahd(lab));
        assert_eq!(ours.len(), reference.len(), "{name}");
        let p = phases.entry(letters.to_string()).or_insert((0, 0, 0, 0.0));
        p.0 += 1;
        let differ = ours
            .iter()
            .zip(&reference)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if differ > 0 {
            p.1 += 1;
            p.2 += differ;
            for (a, b) in ours.iter().zip(&reference) {
                p.3 = p.3.max((a - b).abs());
            }
            write_f32(&dir.join(format!("{name}.ahd_engine.f32")), &ours);
        }
    }
    for (letters, (n, files, samples, max)) in &phases {
        eprintln!(
            "{letters}: {n} mosaics, {files} not bit-identical to R2's ahd_median ({samples} samples, max |Δ| {max:e})"
        );
    }
    // The cost at 24 MP.
    let first = kodak
        .iter()
        .find(|e| e["cfa"] == "RGGB")
        .expect("an RGGB Kodak mosaic");
    let (sw, sh) = (
        first["width"].as_u64().unwrap() as usize,
        first["height"].as_u64().unwrap() as usize,
    );
    let source = read_f32(&dir.join(format!("{}.mosaic.f32", first["name"].as_str().unwrap())));
    let (w, h) = (6000, 3996);
    let (pw, ph) = (sw / 6 * 6, sh / 6 * 6);
    let mosaic: Vec<f32> = (0..h)
        .flat_map(|y| {
            let source = &source;
            (0..w).map(move |x| source[(y % ph) * sw + x % pw])
        })
        .collect();
    let cfa = cfa_of("RGGB");
    for (label, bayer) in [("PPG", Bayer::Ppg), ("AHD + median", Bayer::Ahd(lab))] {
        let _ = run(&mosaic, w, h, &cfa, bayer);
        let mut ms: Vec<f64> = (0..3)
            .map(|_| {
                let start = Instant::now();
                let _ = run(&mosaic, w, h, &cfa, bayer);
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "24 MP {label}: {:.0} ms ({THREADS} threads, the median of 3)",
            ms[1]
        );
    }
    assert!(
        phases.values().all(|p| p.1 == 0),
        "not bit-identical to R2's reference: score the ahd_engine files"
    );
}
