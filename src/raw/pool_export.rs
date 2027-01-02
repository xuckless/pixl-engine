//! Pass 135, by hand: the pool's mosaic export, for 0.20.0's demosaic
//! students (the mosaic pairs). Test-only:
//! nothing here ships, and the engine grows no sink for this plane.
//!
//! A student is trained on mosaics as the learned demosaic meets them: the
//! Scene develop's scaled, white-balanced mosaic in camera space, 1.0 = clip
//! of the white balance's weakest channel, before the model's own ÷ `k` and
//! sRGB curve (`Learned::make_band`). That is the band steps under
//! `Rebuild::AsIs` over the whole area the demosaic reads, the plan
//! `raw_scene::learned_demosaic` hands its model, and [`plane`] runs that
//! plan. The develop itself is asked first: its refusals are the export's,
//! and its report gives the multipliers and the matrix as it applied them, so
//! nothing here derives a number of its own.
//!
//! The settings ([`scene`]): white balance as shot, highlights unclipped,
//! crop `Best`, no denoise on either side of the demosaic, full resolution,
//! a DNG's opcode lists applied, the container's colour.
//!
//! **The plane is the area Scene demosaics, not its crop.** Scene demosaics
//! the active area and crops afterwards, so the model sees the photosites
//! outside the default crop too: the sidecar's `crop` says where Scene's
//! frame lies in the plane, and its `cfa` is anchored at the plane's first
//! photosite (a crop whose corner is not a multiple of the tile's side
//! starts on another phase of it). Nothing is turned: the plane lies as the
//! sensor does.
//!
//! [`the_pool_is_exported`] reads
//! - `PIXL_POOL_LIST`: a TSV, one source a line, `<id>\t<absolute path>`;
//! - `PIXL_POOL_OUT`: the output folder (made when missing);
//! - `PIXL_POOL_THREADS`: the thread count (no default);
//!
//! and writes per source, each file whole or not at all
//! (`atomic_write::write_atomic`):
//! - `<id>.mosaic.f32`: little-endian `f32`, `width × height`, row major;
//! - `<id>.json`:
//!   - `width`, `height`: the plane's;
//!   - `family`: `bayer` or `xtrans`;
//!   - `cfa`: the tile row by row from the plane's first photosite, in
//!     `R`/`G`/`B` (4 letters for Bayer, 36 for X-Trans);
//!   - `white_balance_gains`: the multipliers applied, red, green, blue (the
//!     smallest is 1);
//!   - `black_level`, `white_level`: the levels the scale read
//!     ([`levels`]), in the file's own sample values;
//!   - `camera_to_pixlrgb`: the 3 × 3, row major, Scene applies to the
//!     demosaiced camera RGB to reach linear PixlRGB (its `f32`s);
//!   - `crop`: `[x, y, width, height]`, Scene's frame in the plane;
//!   - `make`, `model`: the camera (LibRaw's normalised names; a DNG's own
//!     Make and Model), `null` when the file names none;
//!   - `source_path`: the path as listed;
//! - or `<id>.error.txt`, the refusal's text, for a source the develop does
//!   not take (a linear DNG, a compression no reader has, a filter that is
//!   neither Bayer nor X-Trans). The run goes on.
//!
//! An id whose pair is already there whole is skipped, so a stopped run is
//! run again as it was.
//!
//! [`the_exported_plane_demosaiced_is_scene`] is the proof: the files of
//! three fixtures, demosaiced by the classic demosaic and taken through the
//! sidecar's crop and matrix, are `convert`'s Scene frame bit for bit.

use std::path::Path;
use std::time::Instant;

use super::bands;
use super::demosaic_model::SceneDemosaic;
use super::profile::{self, Profile};
use super::sensor::{self, Area, Layout, Levels, Sensor};
use crate::ai::session::Sessions;
use crate::cancel::Cancel;
use crate::color::{ColourPolicy, hdr, pixlrgb};
use crate::decode::decode_capped;
use crate::demosaic::{self, Cfa};
use crate::error::PixlError;
use crate::framing::Orientation;
use crate::graph::lower::convert::Written;
use crate::limits::Cap;
use crate::raw_scene;
use crate::request::{
    CameraColour, ConvertRequest, Depth, Dither, DngCrop, DngOpcodes, Encode, Highlights,
    InputFormat, MetadataPolicy, PixelSpec, RawMode, RawResolution, RawWhiteBalance, Resampler,
    Resize, Sink, Source, TiffCompression,
};

/// The develop the pool is exported under.
fn scene() -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: SceneDemosaic::Classic,
    }
}

/// Decode `data` as `to_pixels_capped` does for [`scene`] (a DNG through
/// PIXL's reader, its opcode lists applied; any other RAW through LibRaw)
/// and hand the frame and the file's orientation to `f`.
fn with_sensor<T>(
    data: &[u8],
    threads: usize,
    f: impl FnOnce(&Sensor<'_>, Orientation) -> Result<T, PixlError>,
) -> Result<T, PixlError> {
    if crate::dng::read::is_dng(data) {
        let dng = crate::dng::read::Dng::parse(data)?;
        let orientation = Orientation::from_exif(dng.orientation()).unwrap_or(Orientation::Normal);
        dng.refuse_non_square()?;
        let (sensor, _) = dng.sensor(threads, Some(DngOpcodes::APPLY))?;
        return f(&sensor, orientation);
    }
    let mut handle = super::open(data, 0)?;
    let info = handle.info().map_err(|e| super::decode_error(&e))?;
    let orientation =
        Orientation::from_exif(sensor::exif_orientation(info.flip)).unwrap_or(Orientation::Normal);
    sensor::refuse_unsupported_frames(&info, true)?;
    super::unpack(&mut handle, crate::cancel::Cancel::NONE)?;
    let sensor = Sensor::from_libraw(&handle, data, true)?;
    f(&sensor, orientation)
}

/// A source's plane and what its sidecar states.
struct Plane {
    width: usize,
    height: usize,
    mosaic: Vec<f32>,
    /// The filter from the plane's first photosite.
    cfa: Cfa,
    family: demosaic::Layout,
    gains: Vec<f32>,
    /// Where the plane lies in the stored image, for the levels.
    area: Area,
    black: Levels,
    white: Levels,
    camera_to_pixlrgb: Vec<f32>,
    /// Scene's frame, relative to the plane.
    crop: Area,
    make: Option<String>,
    model: Option<String>,
    /// The seconds the develop asked for its report took.
    report_s: f64,
}

/// The mosaic [`scene`]'s learned demosaic would receive from `sensor`.
fn plane(sensor: &Sensor<'_>, threads: usize) -> Result<Plane, PixlError> {
    // The develop itself, for its refusals and its report. Its frame is
    // dropped: nothing is turned, and only the report is read.
    let start = Instant::now();
    let (_, report) = super::develop_sensor(
        sensor,
        scene(),
        None,
        Orientation::Normal,
        threads,
        Cancel::NONE,
        Sessions::of(&[]),
        None,
    )?;
    let report = report.expect("a Scene develop reports what it did");
    let report_s = start.elapsed().as_secs_f64();

    // What `raw_scene::develop` reads and keeps at full resolution under
    // `DngCrop::Best`, and the filter as its demosaic sees it.
    let (area, keep) = raw_scene::areas(sensor, DngCrop::Best);
    let Layout::Cfa(cfa) = &sensor.layout else {
        unreachable!("the develop refuses a frame with no colour filter array")
    };
    let cfa = cfa.shifted(area.x, area.y);
    let family = cfa
        .layout()
        .expect("the develop refuses a filter that is neither Bayer nor X-Trans");
    let whole = Area { x: 0, y: 0, ..area };
    // `learned_demosaic`'s own plan over the area: the scale, the white
    // balance and `Highlights::Unclipped`'s step, the samples as they are.
    let steps = bands::Plan {
        sensor,
        area,
        keep: whole,
        scaling: true,
        multipliers: Some(report.multipliers.clone()),
        step: bands::MosaicStep::Count { clamp: false },
        rebuild: bands::Rebuild::AsIs,
        mosaic: None,
    };
    let mut mosaic = Vec::with_capacity(area.width * area.height);
    bands::run_in_order(&steps, threads, Cancel::NONE, &mut |_, _, px| {
        mosaic.extend_from_slice(px);
        Ok(())
    })?;
    Ok(Plane {
        width: area.width,
        height: area.height,
        mosaic,
        cfa,
        family,
        gains: report.multipliers,
        area,
        black: sensor.black.clone(),
        white: sensor.white.clone(),
        camera_to_pixlrgb: report.camera_to_working,
        crop: keep.unwrap_or(whole),
        make: sensor.camera.as_ref().map(|c| c.make.clone()),
        model: sensor.camera.as_ref().map(|c| c.model.clone()),
        report_s,
    })
}

/// A filter's tile row by row in `R`/`G`/`B`, whatever the camera calls its
/// colours.
fn letters(cfa: &Cfa) -> String {
    let (tw, th) = cfa.size();
    (0..th)
        .flat_map(|row| (0..tw).map(move |col| b"RGB"[cfa.colour(row, col)] as char))
        .collect()
}

/// A level as the sidecar states it: its `width × height` tile, `values`
/// row by row, anchored at the plane's first photosite (as `cfa` is) and
/// repeating from there; and where the file states a level per row or per
/// column (a DNG's BlackLevelDeltaV and BlackLevelDeltaH), `delta_rows` and
/// `delta_cols`, a value per row and per column of the plane, else `null`.
/// The level at the plane's `(row, col)` is `values[(row % height) · width +
/// col % width] + delta_rows[row] + delta_cols[col]`.
fn levels(level: &Levels, area: Area) -> serde_json::Value {
    let values: Vec<f32> = (0..level.height)
        .flat_map(|row| {
            (0..level.width).map(move |col| {
                let at =
                    ((area.y + row) % level.height) * level.width + (area.x + col) % level.width;
                level.values[at * level.samples]
            })
        })
        .collect();
    let delta = |d: &Option<Vec<f32>>, first: usize, count: usize| {
        d.as_ref().map(|d| {
            (first..first + count)
                .map(|i| d.get(i).copied().unwrap_or(0.0))
                .collect::<Vec<f32>>()
        })
    };
    serde_json::json!({
        "width": level.width,
        "height": level.height,
        "values": values,
        "delta_rows": delta(&level.rows, area.y, area.height),
        "delta_cols": delta(&level.cols, area.x, area.width),
    })
}

/// `<id>.json` for `plane`, exported from `source_path`.
fn sidecar(plane: &Plane, source_path: &str) -> serde_json::Value {
    serde_json::json!({
        "width": plane.width,
        "height": plane.height,
        "family": match plane.family {
            demosaic::Layout::Bayer => "bayer",
            demosaic::Layout::XTrans => "xtrans",
        },
        "cfa": letters(&plane.cfa),
        "white_balance_gains": plane.gains,
        "black_level": levels(&plane.black, plane.area),
        "white_level": levels(&plane.white, plane.area),
        "camera_to_pixlrgb": plane.camera_to_pixlrgb,
        "crop": [plane.crop.x, plane.crop.y, plane.crop.width, plane.crop.height],
        "make": plane.make,
        "model": plane.model,
        "source_path": source_path,
    })
}

/// The plane of the file at `path`, or why there is none: the file cannot
/// be read, the develop refuses it, or a sample is not a number (a training
/// file is never handed one).
fn export(path: &str, threads: usize) -> Result<Plane, String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let plane = with_sensor(&data, threads, |sensor, _| plane(sensor, threads))
        .map_err(|e| e.to_string())?;
    match plane.mosaic.iter().position(|v| !v.is_finite()) {
        Some(at) => Err(format!(
            "the mosaic's photosite ({}, {}) is {}, not a number",
            at % plane.width,
            at / plane.width,
            plane.mosaic[at]
        )),
        None => Ok(plane),
    }
}

/// Whether `id`'s pair is in `out` whole: its sidecar reads, and its plane
/// holds the sidecar's `width × height` samples.
fn complete(out: &Path, id: &str) -> bool {
    let Ok(text) = std::fs::read_to_string(out.join(format!("{id}.json"))) else {
        return false;
    };
    let Ok(side) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let (Some(w), Some(h)) = (side["width"].as_u64(), side["height"].as_u64()) else {
        return false;
    };
    std::fs::metadata(out.join(format!("{id}.mosaic.f32"))).is_ok_and(|m| m.len() == w * h * 4)
}

/// What a run did, a source each.
#[derive(Debug, Default, PartialEq, Eq)]
struct Counts {
    written: usize,
    refused: usize,
    skipped: usize,
}

/// Export every source of `list` (the TSV's text) into `out`, a line
/// printed per source. A line that is not `<id>\t<path>`, or a file that
/// cannot be written, stops the run; a source's own failure does not.
fn run(list: &str, out: &Path, threads: usize) -> Counts {
    std::fs::create_dir_all(out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let write = |path: String, bytes: &[u8]| {
        crate::atomic_write::write_atomic(&path, bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
    };
    let mut counts = Counts::default();
    for (n, line) in list.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let (id, path) = line
            .split_once('\t')
            .unwrap_or_else(|| panic!("line {}: not `<id>\\t<absolute path>`: {line:?}", n + 1));
        assert!(
            !id.is_empty() && !id.contains(['/', '\\']),
            "line {}: the id {id:?} cannot name a file",
            n + 1
        );
        let at = |suffix: &str| -> String {
            out.join(format!("{id}.{suffix}"))
                .to_str()
                .expect("a UTF-8 output path")
                .to_string()
        };
        if complete(out, id) {
            println!("skipped {id}");
            counts.skipped += 1;
            continue;
        }
        let start = Instant::now();
        match export(path, threads) {
            Ok(plane) => {
                // The sidecar last: it is what says the pair is whole.
                let bytes: Vec<u8> = plane.mosaic.iter().flat_map(|v| v.to_le_bytes()).collect();
                write(at("mosaic.f32"), &bytes);
                let side = serde_json::to_string_pretty(&sidecar(&plane, path))
                    .expect("a sidecar is plain JSON");
                write(at("json"), side.as_bytes());
                // An earlier run's refusal no longer stands.
                let _ = std::fs::remove_file(at("error.txt"));
                println!(
                    "written {id}: {} × {} {:?} {}, {:.1} s ({:.1} s of it the develop asked for its report)",
                    plane.width,
                    plane.height,
                    plane.family,
                    letters(&plane.cfa),
                    start.elapsed().as_secs_f64(),
                    plane.report_s
                );
                counts.written += 1;
            }
            Err(why) => {
                write(at("error.txt"), format!("{why}\n").as_bytes());
                println!("refused {id}: {why}");
                counts.refused += 1;
            }
        }
    }
    counts
}

#[test]
#[ignore = "by hand: PIXL_POOL_LIST and PIXL_POOL_OUT name the pool's sources and the output folder"]
fn the_pool_is_exported() {
    let var =
        |name: &str, what: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name}: {what}"));
    let list = var(
        "PIXL_POOL_LIST",
        "a TSV, one source a line, `<id>\\t<absolute path>`",
    );
    let out = var("PIXL_POOL_OUT", "the output folder");
    let threads = var("PIXL_POOL_THREADS", "the thread count (no default)");
    let threads: usize = threads
        .parse()
        .ok()
        .filter(|t| (1..=1024).contains(t))
        .unwrap_or_else(|| panic!("PIXL_POOL_THREADS: {threads:?} is not a count in 1..=1024"));
    let text = std::fs::read_to_string(&list).unwrap_or_else(|e| panic!("{list}: {e}"));
    let counts = run(&text, Path::new(&out), threads);
    println!(
        "the pool's export: {} written, {} refused, {} skipped",
        counts.written, counts.refused, counts.skipped
    );
}

// ── The proof ───────────────────────────────────────────────────────────────

const THREADS: usize = 8;

fn fixture(folder: &str, name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(folder)
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {} (tests/raws is fetched: `sh tests/raws/fetch.sh`)",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

/// A folder of this run's own in the temp directory.
fn scratch() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "pixl-pool-export-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// What the proof needs that no sidecar holds: Markesteijn's CIELAB matrix
/// (the white-balanced camera → XYZ, D65 at `(1, 1, 1)`), and beside it the
/// camera → working matrix it is made from, as `f32`. Both as
/// `raw_scene::develop` makes them under [`scene`], its lines transcribed:
/// the second is held to the report's bits below, and a matrix an ulp off
/// would turn a direction somewhere in an X-Trans frame.
fn lab_matrix(sensor: &Sensor<'_>) -> ([[f32; 3]; 3], Vec<f32>) {
    let profile = Profile::of(sensor, &CameraColour::Container).unwrap();
    let matrices = raw_scene::camera_matrices(&profile.matrices);
    let neutral = sensor.as_shot_neutral.as_deref().unwrap();
    let neutral = [neutral[0], neutral[1], neutral[2]];
    let (_, kelvin) = raw_scene::white_of_neutral(&matrices, neutral).unwrap();
    let working_to_xyz = pixlrgb::rgb_to_xyz();
    let (to_working, _) = profile::to_rgb(
        &matrices,
        profile.analog_balance,
        kelvin,
        neutral,
        &working_to_xyz,
    );
    let camera_to_xyz = hdr::mul(&working_to_xyz, &to_working);
    const D65: [f64; 3] = [0.95047, 1.0, 1.08883];
    (
        std::array::from_fn(|i| camera_to_xyz[i].map(|v| (v / D65[i]) as f32)),
        to_working.iter().flatten().map(|&v| v as f32).collect(),
    )
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The public `convert` of the RAW at `path` under [`scene`], into the
/// working space's floats: the develop's frame as it is.
fn request(path: &str) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(path.to_string()),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Tiff {
            compression: TiffCompression::None,
        },
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Preserve,
        raw: Some(scene()),
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: THREADS as u32,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance: None,
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: None,
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

/// `id`'s files in `out`, read as the harness will read them, are Scene's
/// frame of the RAW at `path`: the plane through the classic demosaic (the
/// filter from the sidecar's letters), the sidecar's crop and its matrix,
/// turned as the file says, against `convert`'s floats.
///
/// **The bound is bit-equality, every sample.** The plane is the one the
/// develop's demosaic reads (the same band steps, the report's multipliers);
/// a whole frame's demosaic is its bands', bit for bit (`bands`' contract);
/// `Highlights::Unclipped` does nothing after the demosaic; and the matrix
/// is the develop's `f32`s in the develop's own expression. So nothing is
/// left to differ, and nothing is excluded.
fn is_scene(out: &Path, id: &str, path: &str, family: &str) {
    let text = std::fs::read_to_string(out.join(format!("{id}.json"))).unwrap();
    let side: serde_json::Value = serde_json::from_str(&text).unwrap();
    let floats = |key: &str| -> Vec<f32> {
        let values = side[key].as_array().unwrap();
        values.iter().map(|v| v.as_f64().unwrap() as f32).collect()
    };
    let whole = |v: &serde_json::Value| v.as_u64().unwrap() as usize;
    let (w, h) = (whole(&side["width"]), whole(&side["height"]));
    let mosaic: Vec<f32> = std::fs::read(out.join(format!("{id}.mosaic.f32")))
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(mosaic.len(), w * h, "{id}");
    assert_eq!(side["family"], family, "{id}");
    assert_eq!(side["source_path"], path, "{id}");
    let tile = side["cfa"].as_str().unwrap();
    let colours: Vec<u8> = tile
        .bytes()
        .map(|b| b"RGB".iter().position(|&l| l == b).unwrap() as u8)
        .collect();
    let side_len = if family == "bayer" { 2 } else { 6 };
    let cfa = Cfa::new(side_len, side_len, colours).unwrap();
    let m = floats("camera_to_pixlrgb");
    let crop: Vec<usize> = side["crop"].as_array().unwrap().iter().map(whole).collect();
    let (cx, cy, cw, ch) = (crop[0], crop[1], crop[2], crop[3]);
    assert!(cx + cw <= w && cy + ch <= h, "{id}: the crop {crop:?}");

    let data = std::fs::read(path).unwrap();
    let (lab, to_working, orientation) = with_sensor(&data, THREADS, |sensor, orientation| {
        let (lab, to_working) = lab_matrix(sensor);
        Ok((lab, to_working, orientation))
    })
    .unwrap();
    drop(data);
    assert_eq!(bits(&to_working), bits(&m), "{id}: the matrix");

    let rgb = demosaic::demosaic(
        &mosaic,
        w,
        h,
        &cfa,
        lab,
        demosaic::Bayer::Ppg,
        THREADS,
        Cancel::NONE,
    )
    .unwrap();
    let mut frame = Vec::with_capacity(cw * ch * 12);
    for y in cy..cy + ch {
        for x in cx..cx + cw {
            let c = &rgb[(y * w + x) * 3..(y * w + x) * 3 + 3];
            for row in m.as_chunks::<3>().0 {
                let v = row[0] * c[0] + row[1] * c[1] + row[2] * c[2];
                frame.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    drop(rgb);
    let mut mine = bands::Oriented::new(cw, ch, 12, orientation);
    mine.placing().place(0, ch, &frame, THREADS);
    drop(frame);
    let (ow, oh) = mine.size();

    let report = crate::convert(request(path)).unwrap();
    let Written::Bytes(file) = report.written else {
        panic!("Sink::Bytes gives bytes");
    };
    let theirs = decode_capped(InputFormat::Tiff, &file, 1, Cap::NONE).unwrap();
    assert_eq!(
        (theirs.width as usize, theirs.height as usize),
        (ow, oh),
        "{id}"
    );
    assert_eq!((theirs.channels, theirs.depth), (3, Depth::F32), "{id}");
    assert_eq!(mine.data.len(), theirs.data.len(), "{id}");
    let (mut differing, mut worst) = (0usize, 0f32);
    for (a, b) in mine
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .zip(theirs.data.as_chunks::<4>().0)
    {
        if a != b {
            differing += 1;
            let a = f32::from_ne_bytes([a[0], a[1], a[2], a[3]]);
            let b = f32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
            worst = worst.max((a - b).abs());
        }
    }
    println!(
        "{id}: the plane {w} × {h} ({family} {tile}), Scene's frame {ow} × {oh} from its crop at ({cx}, {cy}), turned {orientation:?}: {differing} of {} samples differ",
        ow * oh * 3
    );
    assert_eq!(
        differing, 0,
        "{id}: samples differ from Scene's, by up to {worst:e}"
    );
}

#[cfg_attr(
    not(all(feature = "raw", feature = "jpeg")),
    ignore = "needs raw and jpeg"
)]
#[test]
#[cfg_attr(
    windows,
    ignore = "tests/raws is not fetched on Windows (ci.yml's windows job runs no RAW suite); the pool is exported on Linux"
)]
fn the_exported_plane_demosaiced_is_scene() {
    // A camera format through LibRaw, portrait, with a default crop; a DNG
    // through PIXL's reader, with GainMaps in its OpcodeList2 and forward
    // matrices; and the X-Trans file the suites hold (tests/raws has none).
    let sources = [
        (
            "canon_350d",
            fixture("raws", "canon_350d_portrait.CR2"),
            "bayer",
        ),
        (
            "pixel6pro",
            fixture("raws", "google_pixel6pro.dng"),
            "bayer",
        ),
        ("xtrans", fixture("images", "xtrans_test.RAF"), "xtrans"),
    ];
    // A linear DNG: Scene reads none.
    let linear = fixture("raws", "adobe_lossy_rgb.DNG");
    let mut list: String = sources
        .iter()
        .map(|(id, path, _)| format!("{id}\t{path}\n"))
        .collect();
    list.push_str(&format!("linear\t{linear}\n"));
    let out = scratch();

    assert_eq!(
        run(&list, &out, THREADS),
        Counts {
            written: 3,
            refused: 1,
            skipped: 0
        }
    );
    // The refusal is the develop's own, and no pair is left for it.
    let why = std::fs::read_to_string(out.join("linear.error.txt")).unwrap();
    let scenes = crate::convert(request(&linear)).unwrap_err().to_string();
    assert_eq!(why.trim_end(), scenes);
    assert!(!out.join("linear.json").exists() && !out.join("linear.mosaic.f32").exists());
    for (id, path, family) in &sources {
        assert!(!out.join(format!("{id}.error.txt")).exists(), "{id}");
        is_scene(&out, id, path, family);
    }
    // A second run finds every pair whole and writes none.
    assert_eq!(
        run(&list, &out, THREADS),
        Counts {
            written: 0,
            refused: 1,
            skipped: 3
        }
    );
    std::fs::remove_dir_all(&out).unwrap();
}

/// The sidecar's level is `Levels::at`'s, photosite for photosite, from a
/// plane that starts off the tile's own origin, with and without a DNG's
/// per-row and per-column deltas.
#[test]
fn a_sidecars_level_is_the_scales_at_every_photosite() {
    let area = Area {
        x: 5,
        y: 3,
        width: 9,
        height: 7,
    };
    let tile = Levels::tile(2, 3, 1, vec![64.0, 65.0, 66.5, 67.0, 68.0, 69.25]);
    let deltas = Levels {
        // Shorter than the stored image, as a file's may be: 0 past its end.
        rows: Some((0..8).map(|i| i as f32 * 0.5).collect()),
        cols: Some((0..20).map(|i| 3.0 - i as f32).collect()),
        ..tile.clone()
    };
    for level in [tile, deltas] {
        let side = levels(&level, area);
        let (tw, th) = (
            side["width"].as_u64().unwrap() as usize,
            side["height"].as_u64().unwrap() as usize,
        );
        let list = |v: &serde_json::Value| -> Option<Vec<f32>> {
            let values = v.as_array()?;
            Some(values.iter().map(|v| v.as_f64().unwrap() as f32).collect())
        };
        let values = list(&side["values"]).unwrap();
        let (rows, cols) = (list(&side["delta_rows"]), list(&side["delta_cols"]));
        assert_eq!(rows.is_some(), level.rows.is_some());
        assert_eq!(cols.is_some(), level.cols.is_some());
        for row in 0..area.height {
            for col in 0..area.width {
                let mut v = values[(row % th) * tw + col % tw];
                if let Some(r) = &rows {
                    v += r[row];
                }
                if let Some(c) = &cols {
                    v += c[col];
                }
                assert_eq!(v, level.at(area.y + row, area.x + col, 0), "({row}, {col})");
            }
        }
    }
}
