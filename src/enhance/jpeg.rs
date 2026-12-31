//! `JpegReconstruct`: a JPEG rebuilt from its DCT coefficients, in `f32`.
//!
//! A JPEG is a list of quantised DCT coefficients. Decoding one to 8-bit
//! pixels rounds three times over — the coefficients were rounded to the
//! quantisation table when the file was written, the inverse DCT's output is
//! rounded to an integer, and so is the colour conversion — and the first
//! rounding is where blocking, ringing and banding come from. This module
//! reads the coefficients themselves, never a decoded pixel, and rebuilds the
//! picture in floating point:
//!
//! 1. **Read.** A marker walk over the whole stream finds the frame, each
//!    component's sampling and the quantisation table it latched at its first
//!    scan (a progressive file may redefine a table between scans), and
//!    libjpeg-turbo's `tj3Transform` with a custom filter and no output hands
//!    over every component's quantised coefficients, entropy decoding done
//!    by libjpeg-turbo and nothing else.
//! 2. **Solve**, per component on its own coded grid (chroma at the
//!    resolution the file stores it): among every image whose block DCT
//!    re-quantises to exactly the file's coefficients, the one with the least
//!    total variation plus `second_order` × the total variation of its
//!    gradient plus `fidelity` × the squared distance of each AC coefficient
//!    from the centre of its interval. [`solve`] states the problem and the
//!    method.
//! 3. **Chroma to the full frame**, by the caller's [`ChromaUpsample`].
//! 4. **YCbCr → RGB** in `f64` per pixel (JFIF / ITU-T T.871), unclamped.
//!
//! Every stage is a function of its inputs alone, cut into runs of whole rows
//! or block rows, so the result is bit-identical whatever `threads` is.

use std::panic::AssertUnwindSafe;
use std::time::Instant;

use turbojpeg::libc::{c_int, c_short, c_uchar, c_void};
use turbojpeg::raw;
use turbojpeg::raw::size_t;

use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::par;
use crate::request::{ChromaUpsample, InputFormat, JpegReconstruct, JpegReconstructReport};

/// The margin inside each quantisation interval the solver keeps to, as a
/// fraction of the step: every coefficient stays in
/// `[(q − ½ + DELTA)·Q, (q + ½ − DELTA)·Q]`, so a reconstruction re-quantises
/// to `q` with room for `f32` rounding in the planes and in the recount.
pub(crate) const DELTA: f32 = 0.01;

/// The split of the primal–dual step: `τ = STEP_BALANCE / L` and
/// `σ = 1 / (STEP_BALANCE · L)`, so `τσL² = 1` whatever it is. Any positive
/// value converges to the same image; this one was chosen by measuring how
/// far the fixture moves toward the solution in a fixed number of iterations
/// (1, 4 and 16 compared with the fidelity term off; 1 was best at every
/// quality).
pub(crate) const STEP_BALANCE: f32 = 1.0;

/// `f32` samples in the file's own encoding, `0..=1` nominal and unclamped,
/// interleaved `channels` per pixel.
pub(crate) struct Reconstructed {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub samples: Vec<f32>,
    pub report: JpegReconstructReport,
}

fn decode_err(detail: impl std::fmt::Display) -> PixlError {
    PixlError::decode(InputFormat::Jpeg, detail)
}

fn refuse(detail: impl std::fmt::Display) -> PixlError {
    PixlError::unsupported("jpeg reconstruct", detail)
}

/// Rebuild `data`, a JPEG, as the step asks. `field` names the step for
/// errors that depend on the file (`enhance[0]`).
pub(crate) fn reconstruct(
    data: &[u8],
    step: &JpegReconstruct,
    field: &str,
    threads: usize,
    cancel: Cancel,
    cap: crate::limits::Cap<'_>,
) -> Result<Reconstructed, PixlError> {
    let header =
        turbojpeg::read_header(data).map_err(|e| decode_err(format!("turbojpeg header: {e}")))?;
    cap.check(header.width as u64, header.height as u64)?;
    if header.is_lossless {
        return Err(refuse(
            "a lossless JPEG has no DCT coefficients to rebuild from — decode it normally",
        ));
    }
    let colour = match header.colorspace {
        turbojpeg::Colorspace::YCbCr => Colour::YCbCr,
        turbojpeg::Colorspace::RGB => Colour::Rgb,
        turbojpeg::Colorspace::Gray => Colour::Grey,
        other => {
            let msg = format!("a {other:?} JPEG is ink, not light");
            return Err(refuse(format!(
                "{msg} — only YCbCr, RGB and greyscale JPEGs are rebuilt"
            )));
        }
    };
    let frame = walk(data)?;
    let expected = if colour == Colour::Grey { 1 } else { 3 };
    if frame.components.len() != expected {
        return Err(refuse(format!(
            "{} components for a {colour:?} JPEG; only 1 (grey) or 3 are rebuilt",
            frame.components.len()
        )));
    }
    let hmax = frame.components.iter().map(|c| c.h).max().unwrap_or(1);
    let vmax = frame.components.iter().map(|c| c.v).max().unwrap_or(1);
    let luma = &frame.components[0];
    if luma.h != hmax || luma.v != vmax {
        return Err(refuse(
            "the first component is not sampled at the highest rate; only files whose luma (or first plane) is full resolution are rebuilt",
        ));
    }
    let mut ratios = Vec::with_capacity(frame.components.len());
    for c in &frame.components {
        let (rh, rv) = (hmax / c.h, vmax / c.v);
        if !(matches!(rh, 1 | 2) && matches!(rv, 1 | 2))
            || !hmax.is_multiple_of(c.h)
            || !vmax.is_multiple_of(c.v)
        {
            return Err(refuse(format!(
                "component {} is sampled {}×{} against {hmax}×{vmax}; only full and half resolution per axis are rebuilt",
                c.id, c.h, c.v
            )));
        }
        ratios.push((rh as usize, rv as usize));
    }
    let subsampled = ratios.iter().any(|&r| r != (1, 1));
    if subsampled && colour == Colour::Rgb {
        return Err(refuse(
            "an RGB JPEG with subsampled components has no luminance to guide them — decode it normally",
        ));
    }
    match (subsampled, step.chroma) {
        (true, None) => {
            return Err(PixlError::invalid(
                &format!("{field}.chroma"),
                format!(
                    "this JPEG stores chroma at {} — name how it reaches the full frame (Triangle or LumaGuided)",
                    sampling_name(colour, &frame.components)
                ),
            ));
        }
        (false, Some(_)) => {
            return Err(PixlError::invalid(
                &format!("{field}.chroma"),
                "this JPEG subsamples nothing — set chroma to None",
            ));
        }
        _ => {}
    }

    let (w, h) = (frame.width as usize, frame.height as usize);
    let mut components = Vec::with_capacity(frame.components.len());
    for (c, &(rh, rv)) in frame.components.iter().zip(&ratios) {
        let dw = (w * c.h as usize).div_ceil(hmax as usize);
        let dh = (h * c.v as usize).div_ceil(vmax as usize);
        let table = c.table.ok_or_else(|| {
            decode_err(format!(
                "component {} is never part of a scan, so no quantisation table was latched for it",
                c.id
            ))
        })?;
        components.push(Plane {
            wib: dw.div_ceil(8),
            hib: dh.div_ceil(8),
            dw,
            dh,
            rh,
            rv,
            table,
        });
    }
    let coefficients = read_coefficients(data, &components)?;

    let start = Instant::now();
    let alpha = step.second_order;
    let mut solved = Vec::with_capacity(components.len());
    let mut mismatches = 0u64;
    let mut checked = 0u64;
    for (plane, q) in components.iter().zip(&coefficients) {
        let x = solve(
            q,
            plane,
            step.iterations,
            alpha,
            step.fidelity,
            threads,
            cancel,
        )?;
        mismatches += requantised_mismatches(&x, q, plane, threads);
        checked += q.len() as u64;
        solved.push(crop(&x, plane.wib * 8, plane.dw, plane.dh));
    }

    // Chroma to the full frame, guided by the first plane when asked.
    let mut full: Vec<Vec<f32>> = Vec::with_capacity(solved.len());
    for (i, (plane, low)) in components.iter().zip(&solved).enumerate() {
        let up = if (plane.rh, plane.rv) == (1, 1) {
            low.clone()
        } else {
            match step.chroma {
                Some(ChromaUpsample::LumaGuided { radius, epsilon }) => luma_guided(
                    &solved[0],
                    low,
                    (w, h),
                    plane,
                    radius as usize,
                    epsilon,
                    threads,
                ),
                // `chroma` is Some exactly when something is subsampled.
                _ => triangle(low, plane, w, h, threads),
            }
        };
        debug_assert_eq!(up.len(), w * h, "component {i}");
        full.push(up);
    }
    drop(solved);

    let (samples, out_of_range) = to_output(&full, colour, w, h, threads);
    let solve_ms = start.elapsed().as_millis() as u64;
    Ok(Reconstructed {
        width: frame.width,
        height: frame.height,
        channels: full.len() as u8,
        samples,
        report: JpegReconstructReport {
            colour: colour.name().to_string(),
            components: frame.components.len() as u8,
            sampling: sampling_name(colour, &frame.components),
            progressive: frame.progressive,
            iterations: step.iterations,
            second_order: step.second_order,
            fidelity: step.fidelity,
            chroma: step.chroma,
            solve_ms,
            coefficients: checked,
            requantised_mismatches: mismatches,
            out_of_range_samples: out_of_range,
        },
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Colour {
    YCbCr,
    Rgb,
    Grey,
}

impl Colour {
    fn name(self) -> &'static str {
        match self {
            Colour::YCbCr => "YCbCr",
            Colour::Rgb => "RGB",
            Colour::Grey => "grey",
        }
    }
}

fn sampling_name(colour: Colour, comps: &[ComponentHeader]) -> String {
    if colour == Colour::Grey {
        return "grey".into();
    }
    let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
    let ratio = |c: &ComponentHeader| (hmax / c.h.max(1), vmax / c.v.max(1));
    let chroma: Vec<_> = comps[1..].iter().map(ratio).collect();
    if chroma.windows(2).any(|p| p[0] != p[1]) {
        return comps
            .iter()
            .map(|c| format!("{}x{}", c.h, c.v))
            .collect::<Vec<_>>()
            .join(",");
    }
    match chroma.first() {
        Some((1, 1)) => "4:4:4".into(),
        Some((2, 1)) => "4:2:2".into(),
        Some((2, 2)) => "4:2:0".into(),
        Some((1, 2)) => "4:4:0".into(),
        _ => comps
            .iter()
            .map(|c| format!("{}x{}", c.h, c.v))
            .collect::<Vec<_>>()
            .join(","),
    }
}

// ── The marker walk ──────────────────────────────────────────────────────────

struct ComponentHeader {
    id: u8,
    h: u8,
    v: u8,
    tq: u8,
    /// The table this component was quantised with, natural order: the one
    /// its `tq` named when the component's first scan began.
    table: Option<[u16; 64]>,
}

struct Frame {
    width: u32,
    height: u32,
    progressive: bool,
    components: Vec<ComponentHeader>,
}

/// Walk every marker from SOI to EOI: the frame header, the quantisation
/// tables in stream order, and for each component the table current when its
/// first scan starts — which is when libjpeg latches it. Entropy-coded data
/// is skipped to the next marker that is not a stuffed byte or a restart.
fn walk(data: &[u8]) -> Result<Frame, PixlError> {
    crate::decode::jpeg::check_scans(data)?;
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err(decode_err("no SOI marker at the start of the stream"));
    }
    let mut tables: [Option<[u16; 64]>; 4] = [None; 4];
    let mut frame: Option<Frame> = None;
    let mut at = 2usize;
    loop {
        // Tolerate fill bytes before a marker, as libjpeg does.
        if at >= data.len() {
            break;
        }
        if data[at] != 0xFF {
            return Err(decode_err(format!(
                "expected a marker at byte {at}, found 0x{:02X}",
                data[at]
            )));
        }
        while at < data.len() && data[at] == 0xFF {
            at += 1;
        }
        let Some(&marker) = data.get(at) else {
            break;
        };
        at += 1;
        match marker {
            0xD9 => break,
            0xD8 | 0x01 | 0xD0..=0xD7 => continue,
            _ => {}
        }
        let len = data
            .get(at..at + 2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]) as usize)
            .ok_or_else(|| decode_err(format!("marker 0x{marker:02X} has no length")))?;
        let seg = data.get(at + 2..at + len).ok_or_else(|| {
            decode_err(format!(
                "marker 0x{marker:02X} claims {len} bytes past the end of the stream"
            ))
        })?;
        at += len;
        match marker {
            0xDB => {
                for (id, zigzag) in crate::decode::jpeg::read_dqt(seg)? {
                    // A step of 0 is not a JPEG (T.81 B.2.4.1), and the
                    // reconstruction divides by it (Pass 98).
                    if zigzag.contains(&0) {
                        return Err(decode_err(format!(
                            "quantisation table {id} has a step of 0, which T.81 does not allow"
                        )));
                    }
                    let slot = tables.get_mut(id as usize).ok_or_else(|| {
                        decode_err(format!("quantisation table id {id} is out of range"))
                    })?;
                    *slot = Some(crate::source_info::unzigzag(&zigzag));
                }
            }
            0xC0 | 0xC1 | 0xC2 | 0xC9 | 0xCA => {
                frame = Some(read_frame(seg, matches!(marker, 0xC2 | 0xCA))?);
            }
            0xC3 | 0xCB => {
                return Err(refuse(
                    "a lossless JPEG has no DCT coefficients to rebuild from — decode it normally",
                ));
            }
            0xC5..=0xC7 | 0xCD..=0xCF => {
                return Err(refuse(
                    "a hierarchical JPEG is refused — decode it normally",
                ));
            }
            0xDA => {
                let f = frame
                    .as_mut()
                    .ok_or_else(|| decode_err("a scan (SOS) before the frame header (SOF)"))?;
                let ns = *seg.first().ok_or_else(|| decode_err("an empty SOS"))? as usize;
                for k in 0..ns {
                    let cs = *seg
                        .get(1 + 2 * k)
                        .ok_or_else(|| decode_err("an SOS shorter than its component count"))?;
                    let c = f
                        .components
                        .iter_mut()
                        .find(|c| c.id == cs)
                        .ok_or_else(|| {
                            decode_err(format!(
                                "a scan names component {cs}, which the frame lacks"
                            ))
                        })?;
                    if c.table.is_none() {
                        c.table = Some(tables[c.tq as usize & 3].ok_or_else(|| {
                            decode_err(format!(
                                "component {} starts a scan before quantisation table {} is defined",
                                c.id, c.tq
                            ))
                        })?);
                    }
                }
                // Skip the entropy-coded segment: to the next 0xFF that is
                // neither a stuffed zero nor a restart marker.
                while at + 1 < data.len() {
                    if data[at] == 0xFF
                        && data[at + 1] != 0x00
                        && !(0xD0..=0xD7).contains(&data[at + 1])
                    {
                        break;
                    }
                    at += 1;
                }
                if at + 1 >= data.len() {
                    at = data.len();
                }
            }
            _ => {}
        }
    }
    frame.ok_or_else(|| decode_err("no frame header (SOFn)"))
}

fn read_frame(seg: &[u8], progressive: bool) -> Result<Frame, PixlError> {
    let short = || decode_err("a frame header (SOF) shorter than its component count");
    let precision = *seg.first().ok_or_else(short)?;
    if precision != 8 {
        return Err(refuse(format!(
            "a {precision}-bit JPEG is refused; only 8-bit JPEGs are rebuilt"
        )));
    }
    let height = u16::from_be_bytes([
        *seg.get(1).ok_or_else(short)?,
        *seg.get(2).ok_or_else(short)?,
    ]);
    let width = u16::from_be_bytes([
        *seg.get(3).ok_or_else(short)?,
        *seg.get(4).ok_or_else(short)?,
    ]);
    if width == 0 || height == 0 {
        return Err(decode_err(format!(
            "a {width}×{height} frame (a DNL-defined height is not supported)"
        )));
    }
    let n = *seg.get(5).ok_or_else(short)? as usize;
    let mut components = Vec::with_capacity(n);
    for k in 0..n {
        let b = seg.get(6 + 3 * k..9 + 3 * k).ok_or_else(short)?;
        let (h, v) = (b[1] >> 4, b[1] & 0x0F);
        if h == 0 || v == 0 {
            return Err(decode_err(format!(
                "component {} has a zero sampling factor",
                b[0]
            )));
        }
        components.push(ComponentHeader {
            id: b[0],
            h,
            v,
            tq: b[2],
            table: None,
        });
    }
    Ok(Frame {
        width: width as u32,
        height: height as u32,
        progressive,
        components,
    })
}

// ── The coefficient read ─────────────────────────────────────────────────────

/// One component's geometry and table.
struct Plane {
    /// Blocks per row and per column of the coded plane.
    wib: usize,
    hib: usize,
    /// The real (downsampled) plane: `ceil(W·h / hmax)` × `ceil(H·v / vmax)`.
    dw: usize,
    dh: usize,
    /// Luma's rate over this component's, per axis: 1 or 2.
    rh: usize,
    rv: usize,
    /// Natural order.
    table: [u16; 64],
}

/// What the custom filter fills: each component's quantised coefficients,
/// blocks in raster order, 64 per block in natural order.
struct Collector {
    planes: Vec<Vec<i16>>,
    /// Blocks per row and per column, as the reader expects them.
    expected: Vec<(usize, usize)>,
    error: Option<String>,
}

/// Frees a TurboJPEG handle when it goes out of scope, whatever path leaves.
struct Handle(raw::tjhandle);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: `self.0` came from `tj3Init`, is non-null (checked when it
        // was made) and is destroyed exactly once, here.
        unsafe { raw::tj3Destroy(self.0) }
    }
}

/// The custom filter `tj3Transform` calls once per block row of each
/// component: copies the row's coefficients out. Never unwinds into C: a
/// panic is caught and reported as a failed callback.
unsafe extern "C" fn collect(
    coeffs: *mut c_short,
    array: raw::tjregion,
    plane: raw::tjregion,
    component: c_int,
    _transform_id: c_int,
    transform: *mut raw::tjtransform,
) -> c_int {
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `transform` is the `tjtransform` passed to `tj3Transform`,
        // whose `data` points at the `Collector` on `read_coefficients`'s
        // stack. That frame outlives the call, and libjpeg-turbo invokes this
        // callback synchronously on the calling thread, one call at a time,
        // so this is the only reference to the collector while it runs.
        let collector = unsafe { &mut *((*transform).data as *mut Collector) };
        // The last iMCU row of a component with a vertical sampling factor
        // above 1 can carry rows past the plane: MCU padding, not image.
        if array.y >= plane.h {
            return Ok(());
        }
        let ci = component as usize;
        let (wib, hib) = (plane.w as usize / 8, plane.h as usize / 8);
        match collector.expected.get(ci) {
            Some(&(ew, eh)) if (ew, eh) == (wib, hib) => {}
            Some(&(ew, eh)) => {
                let got = format!("component {ci} arrives as {wib}×{hib} blocks");
                return Err(format!("{got}; the frame header implies {ew}×{eh}"));
            }
            None => return Err(format!("component {ci} is not in the frame header")),
        }
        let dst = &mut collector.planes[ci];
        if dst.is_empty() {
            dst.resize(wib * hib * 64, 0);
        }
        let row = array.y as usize / 8;
        let count = wib * 64;
        // SAFETY: libjpeg-turbo passes `barray[y][0]`, a row of at least
        // `width_in_blocks` (= `plane.w / 8`) contiguous JBLOCKs of 64 JCOEFs
        // (`short`) each, valid for the duration of this call.
        let src = unsafe { std::slice::from_raw_parts(coeffs as *const i16, count) };
        dst[row * count..(row + 1) * count].copy_from_slice(src);
        Ok(())
    }));
    match outcome {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            // SAFETY: as above; the closure has returned, so no other
            // reference to the collector is live.
            let collector = unsafe { &mut *((*transform).data as *mut Collector) };
            collector.error = Some(e);
            -1
        }
        Err(_) => -1,
    }
}

/// Every component's quantised coefficients, read by libjpeg-turbo's
/// lossless transformer with a custom filter and no output image.
fn read_coefficients(data: &[u8], planes: &[Plane]) -> Result<Vec<Vec<i16>>, PixlError> {
    // SAFETY: `tj3Init` takes no pointers; a null return is handled.
    let handle = unsafe { raw::tj3Init(raw::TJINIT_TJINIT_TRANSFORM as c_int) };
    if handle.is_null() {
        return Err(decode_err("could not create a TurboJPEG transformer"));
    }
    let handle = Handle(handle);
    // SAFETY: a live handle and a documented parameter.
    unsafe {
        raw::tj3Set(handle.0, raw::TJPARAM_TJPARAM_STOPONWARNING as c_int, 1);
    }
    let mut collector = Collector {
        planes: vec![Vec::new(); planes.len()],
        expected: planes.iter().map(|p| (p.wib, p.hib)).collect(),
        error: None,
    };
    let transform = raw::tjtransform {
        r: raw::tjregion {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        },
        op: raw::TJXOP_TJXOP_NONE as c_int,
        options: (raw::TJXOPT_NOOUTPUT | raw::TJXOPT_COPYNONE) as c_int,
        data: &mut collector as *mut Collector as *mut c_void,
        customFilter: Some(collect),
    };
    // `tj3Transform` checks these are non-null even with no output.
    let mut dst: *mut c_uchar = std::ptr::null_mut();
    let mut dst_size: size_t = 0;
    // SAFETY: `data` is a live slice for the whole call; `dst`/`dst_size`
    // are valid out-pointers (unused under TJXOPT_NOOUTPUT); `transform` and
    // the collector it points at live until the call returns, and the
    // callback only runs inside it.
    let rc = unsafe {
        raw::tj3Transform(
            handle.0,
            data.as_ptr(),
            data.len() as size_t,
            1,
            &mut dst,
            &mut dst_size,
            &transform,
        )
    };
    if !dst.is_null() {
        // SAFETY: anything TurboJPEG allocated into `dst` is freed with its
        // own allocator, once.
        unsafe { raw::tj3Free(dst as *mut c_void) };
    }
    if rc != 0 {
        if let Some(e) = collector.error.take() {
            return Err(decode_err(e));
        }
        // SAFETY: a live handle; the string is copied before the handle drops.
        let msg = unsafe {
            let p = raw::tj3GetErrorStr(handle.0);
            if p.is_null() {
                "unknown error".to_string()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(decode_err(format!("reading the coefficients: {msg}")));
    }
    for (ci, (plane, p)) in planes.iter().zip(&collector.planes).enumerate() {
        if p.len() != plane.wib * plane.hib * 64 {
            return Err(decode_err(format!(
                "component {ci}: {} coefficients read, {} expected",
                p.len(),
                plane.wib * plane.hib * 64
            )));
        }
    }
    Ok(collector.planes)
}

// ── The transform ────────────────────────────────────────────────────────────

/// The orthonormal 8-point DCT-II basis, `M[u][x] = C(u)/2 · cos((2x+1)uπ/16)`
/// with `C(0) = 1/√2`, `C(u) = 1` otherwise — JPEG's own FDCT definition.
fn basis_f64() -> [[f64; 8]; 8] {
    let mut m = [[0f64; 8]; 8];
    for (u, row) in m.iter_mut().enumerate() {
        let c = if u == 0 {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        for (x, v) in row.iter_mut().enumerate() {
            *v = c / 2.0 * (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos();
        }
    }
    m
}

fn basis() -> [[f32; 8]; 8] {
    basis_f64().map(|r| r.map(|v| v as f32))
}

/// Inverse DCT of one block, natural order in, row-major samples out. Every
/// sum runs in the same order, with no fused multiply-add.
fn idct(m: &[[f32; 8]; 8], coef: &[f32; 64], out: &mut [f32; 64]) {
    let mut t = [0f32; 64];
    // t[v][x] = Σ_u M[u][x] · F[v][u]
    for v in 0..8 {
        for x in 0..8 {
            let mut s = 0f32;
            for u in 0..8 {
                s += m[u][x] * coef[v * 8 + u];
            }
            t[v * 8 + x] = s;
        }
    }
    // f[y][x] = Σ_v M[v][y] · t[v][x]
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0f32;
            for v in 0..8 {
                s += m[v][y] * t[v * 8 + x];
            }
            out[y * 8 + x] = s;
        }
    }
}

/// Forward DCT of one block, the transpose of [`idct`].
fn fdct(m: &[[f32; 8]; 8], block: &[f32; 64], out: &mut [f32; 64]) {
    let mut t = [0f32; 64];
    // t[y][u] = Σ_x M[u][x] · f[y][x]
    for y in 0..8 {
        for u in 0..8 {
            let mut s = 0f32;
            for x in 0..8 {
                s += m[u][x] * block[y * 8 + x];
            }
            t[y * 8 + u] = s;
        }
    }
    // F[v][u] = Σ_y M[v][y] · t[y][u]
    for v in 0..8 {
        for u in 0..8 {
            let mut s = 0f32;
            for y in 0..8 {
                s += m[v][y] * t[y * 8 + u];
            }
            out[v * 8 + u] = s;
        }
    }
}

/// The dequantised inverse DCT of the whole coded plane, level shift
/// included: the exact float decode, and the solver's starting point.
fn dequantised(q: &[i16], plane: &Plane, threads: usize) -> Vec<f32> {
    let m = basis();
    let pw = plane.wib * 8;
    let mut x = vec![0f32; pw * plane.hib * 8];
    par::for_each_run_min(
        &mut x,
        pw * 8,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first_row, rows| {
            let mut coef = [0f32; 64];
            let mut out = [0f32; 64];
            for (bri, band) in rows.chunks_exact_mut(pw * 8).enumerate() {
                let by = first_row + bri;
                for bx in 0..plane.wib {
                    let b = (by * plane.wib + bx) * 64;
                    for k in 0..64 {
                        coef[k] = q[b + k] as f32 * plane.table[k] as f32;
                    }
                    idct(&m, &coef, &mut out);
                    for y in 0..8 {
                        for xx in 0..8 {
                            band[y * pw + bx * 8 + xx] = out[y * 8 + xx] + 128.0;
                        }
                    }
                }
            }
        },
    );
    x
}

// ── The solve ────────────────────────────────────────────────────────────────

/// The reconstruction of one component plane (the whole coded grid, block
/// padding included), in code values.
///
/// **Problem.** With `x` the plane, `∇` forward differences (zero across the
/// last row and column), and `∇²x = (∂xx, ∂yy, √2·∂y∂x)` (Neumann second
/// differences and the forward mixed difference, so `‖∇²x‖` is the Frobenius
/// norm of the Hessian):
///
/// ```text
/// minimise   Σ |∇x|₂  +  α · Σ |∇²x|₂  +  (μ/2) · Σ_b Σ_{k≥1} ((F_bk − q_bk·Q_k) / Q_k)²
/// subject to every block b and frequency k:
///            F_bk = DCT(x_b − 128)_k ∈ [(q_k − ½ + δ)·Q_k, (q_k + ½ − δ)·Q_k]
/// ```
///
/// The last term holds each AC coefficient to the centre of its interval in
/// units of the interval, so μ means the same at any quality. Without it
/// (μ = 0) the solution is the smoothest consistent image, which flattens
/// texture the file did keep; with it the AC part is strongly convex and
/// converges in a few tens of iterations. The DC coefficient is left free
/// inside its interval: banding is block means stepping, and a ramp of block
/// means is only reachable if they may move to the edges of their
/// intervals.
///
/// The constraint set is a box in the orthonormal block-DCT domain and the
/// fidelity is separable there, so the proximal step of both together is
/// exact, coefficient by coefficient: `clamp((F + w·qQ) / (1 + w), box)`
/// with `w = τμ / Q²` for AC and `w = 0` for DC, between a forward and an
/// inverse DCT.
///
/// **Method.** Chambolle–Pock (PDHG) with `K = [∇; α∇²]`, `L² = 8 + 64α²`
/// (bounds on `‖∇‖²` and `‖∇²‖²`), `τ = STEP_BALANCE / L`,
/// `σ = 1 / (STEP_BALANCE · L)`: from `x₀` the dequantised decode,
/// `x̄₀ = x₀`, duals `p = r = 0`, each iteration is
///
/// ```text
/// p ← proj_{|·|≤1}(p + σ∇x̄)          r ← proj_{|·|≤1}(r + σα∇²x̄)
/// x⁺ ← prox(x − τ(∇ᵀp + α∇²ᵀr))       x̄ ← 2x⁺ − x,  x ← x⁺
/// ```
///
/// and the output is the last `x⁺`, which is inside the constraint set by
/// construction. The dual step reads `x̄` and writes the duals of its own
/// rows; the primal step reads the duals and writes whole block rows, so
/// both cut into runs without any value depending on the cut.
fn solve(
    q: &[i16],
    plane: &Plane,
    iterations: u32,
    alpha: f32,
    mu: f32,
    threads: usize,
    cancel: Cancel,
) -> Result<Vec<f32>, PixlError> {
    let x0 = dequantised(q, plane, threads);
    if iterations == 0 {
        return Ok(x0);
    }
    let (pw, ph) = (plane.wib * 8, plane.hib * 8);
    let l = (8.0 + 64.0 * alpha * alpha).sqrt();
    let tau = STEP_BALANCE / l;
    let sigma = 1.0 / (STEP_BALANCE * l);
    let second = alpha > 0.0;
    let m = basis();
    // (x, x̄) per sample, and (p₁, p₂, r₁, r₂, r₃).
    let mut primal: Vec<[f32; 2]> = x0.iter().map(|&v| [v, v]).collect();
    drop(x0);
    let mut dual: Vec<[f32; 5]> = vec![[0.0; 5]; pw * ph];
    let root2 = std::f32::consts::SQRT_2;

    for _ in 0..iterations {
        cancel.check("enhance")?;
        // ── dual ascent ──
        {
            let primal = &primal;
            let ubar = |i: usize, j: usize| primal[i * pw + j][1];
            par::for_each_run_min(
                &mut dual,
                pw,
                par::min_rows(pw),
                &crate::par::Threads::Scoped(threads as u32),
                |first, rows| {
                    for (ri, row) in rows.chunks_exact_mut(pw).enumerate() {
                        let i = first + ri;
                        for (j, d) in row.iter_mut().enumerate() {
                            let u = ubar(i, j);
                            let dx = if j + 1 < pw { ubar(i, j + 1) - u } else { 0.0 };
                            let dy = if i + 1 < ph { ubar(i + 1, j) - u } else { 0.0 };
                            let p1 = d[0] + sigma * dx;
                            let p2 = d[1] + sigma * dy;
                            let n = (p1 * p1 + p2 * p2).sqrt();
                            if n > 1.0 {
                                d[0] = p1 / n;
                                d[1] = p2 / n;
                            } else {
                                d[0] = p1;
                                d[1] = p2;
                            }
                            if second {
                                let back_x = if j > 0 { u - ubar(i, j - 1) } else { 0.0 };
                                let back_y = if i > 0 { u - ubar(i - 1, j) } else { 0.0 };
                                let axx = dx - back_x;
                                let ayy = dy - back_y;
                                let cxy = if i + 1 < ph && j + 1 < pw {
                                    (ubar(i + 1, j + 1) - ubar(i + 1, j)) - dx
                                } else {
                                    0.0
                                };
                                let s = sigma * alpha;
                                let r1 = d[2] + s * axx;
                                let r2 = d[3] + s * ayy;
                                let r3 = d[4] + s * (root2 * cxy);
                                let n = (r1 * r1 + r2 * r2 + r3 * r3).sqrt();
                                if n > 1.0 {
                                    d[2] = r1 / n;
                                    d[3] = r2 / n;
                                    d[4] = r3 / n;
                                } else {
                                    d[2] = r1;
                                    d[3] = r2;
                                    d[4] = r3;
                                }
                            }
                        }
                    }
                },
            );
        }
        // ── primal descent, then the projection, block row by block row ──
        {
            let dual = &dual;
            let dv = |i: usize, j: usize, c: usize| dual[i * pw + j][c];
            par::for_each_run_min(
                &mut primal,
                pw * 8,
                1,
                &crate::par::Threads::Scoped(threads as u32),
                |first_br, rows| {
                    let mut block = [0f32; 64];
                    let mut coef = [0f32; 64];
                    for (bri, band) in rows.chunks_exact_mut(pw * 8).enumerate() {
                        let by = first_br + bri;
                        for bx in 0..plane.wib {
                            for yy in 0..8 {
                                let i = by * 8 + yy;
                                for xx in 0..8 {
                                    let j = bx * 8 + xx;
                                    // ∇ᵀp
                                    let mut g = 0f32;
                                    if j >= 1 {
                                        g += dv(i, j - 1, 0);
                                    }
                                    if j + 2 <= pw {
                                        g -= dv(i, j, 0);
                                    }
                                    if i >= 1 {
                                        g += dv(i - 1, j, 1);
                                    }
                                    if i + 2 <= ph {
                                        g -= dv(i, j, 1);
                                    }
                                    if second {
                                        // A r₁ and B r₂: the Neumann second
                                        // difference, its own adjoint.
                                        let r1 = dv(i, j, 2);
                                        let fx = if j + 1 < pw {
                                            dv(i, j + 1, 2) - r1
                                        } else {
                                            0.0
                                        };
                                        let bxd = if j > 0 { r1 - dv(i, j - 1, 2) } else { 0.0 };
                                        let r2 = dv(i, j, 3);
                                        let fy = if i + 1 < ph {
                                            dv(i + 1, j, 3) - r2
                                        } else {
                                            0.0
                                        };
                                        let byd = if i > 0 { r2 - dv(i - 1, j, 3) } else { 0.0 };
                                        // Cᵀ r₃ = Dx⁺ᵀ Dy⁺ᵀ r₃.
                                        let wy = |jj: usize| {
                                            let mut w = 0f32;
                                            if i >= 1 {
                                                w += dv(i - 1, jj, 4);
                                            }
                                            if i + 2 <= ph {
                                                w -= dv(i, jj, 4);
                                            }
                                            w
                                        };
                                        let mut ct = 0f32;
                                        if j >= 1 {
                                            ct += wy(j - 1);
                                        }
                                        if j + 2 <= pw {
                                            ct -= wy(j);
                                        }
                                        g += alpha * ((fx - bxd) + (fy - byd) + root2 * ct);
                                    }
                                    let x = band[yy * pw + j][0];
                                    block[yy * 8 + xx] = x - tau * g - 128.0;
                                }
                            }
                            fdct(&m, &block, &mut coef);
                            let b = (by * plane.wib + bx) * 64;
                            for k in 0..64 {
                                let step = plane.table[k] as f32;
                                let qk = q[b + k] as f32;
                                let lo = (qk - 0.5 + DELTA) * step;
                                let hi = (qk + 0.5 - DELTA) * step;
                                let wk = if k == 0 {
                                    0.0
                                } else {
                                    tau * mu / (step * step)
                                };
                                let pulled = (coef[k] + wk * qk * step) / (1.0 + wk);
                                coef[k] = pulled.clamp(lo, hi);
                            }
                            idct(&m, &coef, &mut block);
                            for yy in 0..8 {
                                for xx in 0..8 {
                                    let s = &mut band[yy * pw + bx * 8 + xx];
                                    let new = block[yy * 8 + xx] + 128.0;
                                    let old = s[0];
                                    *s = [new, 2.0 * new - old];
                                }
                            }
                        }
                    }
                },
            );
        }
    }
    Ok(primal.into_iter().map(|s| s[0]).collect())
}

/// How many coefficients of `x` re-quantise to something other than the
/// file's: the block DCT in `f64`, divided by the step, rounded. An integer
/// sum per run, so the count does not depend on `threads`.
fn requantised_mismatches(x: &[f32], q: &[i16], plane: &Plane, threads: usize) -> u64 {
    let m = basis_f64();
    let pw = plane.wib * 8;
    par::map_ranges_min(
        plane.hib,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut wrong = 0u64;
            let mut t = [0f64; 64];
            for by in first..first + count {
                for bx in 0..plane.wib {
                    for y in 0..8 {
                        for u in 0..8 {
                            let mut s = 0f64;
                            for xx in 0..8 {
                                s += m[u][xx] * (x[(by * 8 + y) * pw + bx * 8 + xx] as f64 - 128.0);
                            }
                            t[y * 8 + u] = s;
                        }
                    }
                    let b = (by * plane.wib + bx) * 64;
                    for (v, mv) in m.iter().enumerate() {
                        for u in 0..8 {
                            let mut s = 0f64;
                            for (y, &c) in mv.iter().enumerate() {
                                s += c * t[y * 8 + u];
                            }
                            let k = v * 8 + u;
                            let back = (s / plane.table[k] as f64).round();
                            if back != q[b + k] as f64 {
                                wrong += 1;
                            }
                        }
                    }
                }
            }
            wrong
        },
    )
    .into_iter()
    .sum()
}

/// Keep the real `dw × dh` of a plane `pw` samples wide.
fn crop(x: &[f32], pw: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(dw * dh);
    for y in 0..dh {
        out.extend_from_slice(&x[y * pw..y * pw + dw]);
    }
    out
}

// ── Chroma to the full frame ─────────────────────────────────────────────────

/// Double one axis with libjpeg's fancy filter in floating point: output
/// `2i` is `¾·in[i] + ¼·in[i−1]`, `2i + 1` is `¾·in[i] + ¼·in[i+1]`, indices
/// clamped to the line — or plain replication when `fancy` is false.
fn double_line(src: &[f32], dst: &mut [f32], fancy: bool) {
    let n = src.len();
    for i in 0..n {
        let (a, b) = if fancy {
            let prev = src[i.saturating_sub(1)];
            let next = src[(i + 1).min(n - 1)];
            (0.75 * src[i] + 0.25 * prev, 0.75 * src[i] + 0.25 * next)
        } else {
            (src[i], src[i])
        };
        if 2 * i < dst.len() {
            dst[2 * i] = a;
        }
        if 2 * i + 1 < dst.len() {
            dst[2 * i + 1] = b;
        }
    }
}

/// Bring a `dw × dh` plane at ratio `(rh, rv)` to `w × h` with the triangle
/// filter, where libjpeg-turbo would use its fancy upsampler: horizontally
/// only when the stored width is above 2 (below that it replicates), and
/// vertically for 4:4:0 always, for 4:2:0 under the same width rule.
fn triangle_plane(
    low: &[f32],
    (dw, dh): (usize, usize),
    (rh, rv): (usize, usize),
    (w, h): (usize, usize),
    threads: usize,
) -> Vec<f32> {
    let fancy_h = rh == 2 && dw > 2;
    let fancy_v = rv == 2 && (rh == 1 || dw > 2);
    // Vertical first, as libjpeg forms its column sums, into `dw × h`.
    let mut tall = vec![0f32; dw * h];
    par::for_each_run_min(
        &mut tall,
        dw,
        par::min_rows(dw),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (ri, out) in rows.chunks_exact_mut(dw).enumerate() {
                let y = first + ri;
                if rv == 1 {
                    out.copy_from_slice(&low[y * dw..(y + 1) * dw]);
                    continue;
                }
                let i = y / 2;
                let near = &low[i * dw..(i + 1) * dw];
                if !fancy_v {
                    out.copy_from_slice(near);
                    continue;
                }
                let far_row = if y.is_multiple_of(2) {
                    i.saturating_sub(1)
                } else {
                    (i + 1).min(dh - 1)
                };
                let far = &low[far_row * dw..(far_row + 1) * dw];
                for ((o, &n), &f) in out.iter_mut().zip(near).zip(far) {
                    *o = 0.75 * n + 0.25 * f;
                }
            }
        },
    );
    let mut out = vec![0f32; w * h];
    par::for_each_run_min(
        &mut out,
        w,
        par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (ri, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = first + ri;
                let src = &tall[y * dw..(y + 1) * dw];
                if rh == 1 {
                    row.copy_from_slice(&src[..w]);
                } else {
                    double_line(src, row, fancy_h);
                }
            }
        },
    );
    out
}

fn triangle(low: &[f32], plane: &Plane, w: usize, h: usize, threads: usize) -> Vec<f32> {
    triangle_plane(
        low,
        (plane.dw, plane.dh),
        (plane.rh, plane.rv),
        (w, h),
        threads,
    )
}

/// Chroma guided by the reconstructed luminance (He & Sun's fast guided
/// filter): the luminance box-averaged onto the chroma grid is the guide
/// there; `a = cov(I, p) / (var(I) + ε)` and `b = mean(p) − a·mean(I)` over
/// `(2r + 1)²` boxes, each then box-averaged again; `a` and `b` come to the
/// full frame through the triangle filter; chroma is `a·Y + b`. In
/// `code / 255` units, so `epsilon` is in (luma / 255)².
fn luma_guided(
    luma: &[f32],
    low: &[f32],
    (w, h): (usize, usize),
    plane: &Plane,
    r: usize,
    eps: f32,
    threads: usize,
) -> Vec<f32> {
    let (dw, dh) = (plane.dw, plane.dh);
    let n = dw * dh;
    // The guide on the chroma grid: each cell's mean over the luma samples
    // it covers inside the frame.
    let mut guide = vec![0f32; n];
    par::for_each_run_min(
        &mut guide,
        dw,
        par::min_rows(dw),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (ri, row) in rows.chunks_exact_mut(dw).enumerate() {
                let cy = first + ri;
                let (y0, y1) = (cy * plane.rv, ((cy + 1) * plane.rv).min(h));
                for (cx, o) in row.iter_mut().enumerate() {
                    let (x0, x1) = (cx * plane.rh, ((cx + 1) * plane.rh).min(w));
                    let mut s = 0f32;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            s += luma[y * w + x];
                        }
                    }
                    *o = s / ((y1 - y0) * (x1 - x0)) as f32 / 255.0;
                }
            }
        },
    );
    let p: Vec<f32> = low.iter().map(|v| v / 255.0).collect();
    let (a, b) = crate::color::detail::guided_coefficients(&guide, &p, dw, dh, r, eps, threads);
    drop((guide, p));
    let a_up = triangle(&a, plane, w, h, threads);
    let b_up = triangle(&b, plane, w, h, threads);
    let mut out = vec![0f32; w * h];
    par::for_each_run(&mut out, 1, threads, |first, run| {
        for (k, o) in run.iter_mut().enumerate() {
            let at = first + k;
            *o = (a_up[at] * (luma[at] / 255.0) + b_up[at]) * 255.0;
        }
    });
    out
}

// ── Colour ───────────────────────────────────────────────────────────────────

/// JFIF's YCbCr → RGB (ITU-T T.871): `Kr = 0.299`, `Kb = 0.114`, so
/// `R = Y + 1.402·Cr′`, `G = Y − 0.344136…·Cb′ − 0.714136…·Cr′`,
/// `B = Y + 1.772·Cb′` with `Cb′ = Cb − 128`, `Cr′ = Cr − 128`, in `f64`,
/// then `/ 255`. Interleaves the planes, counts samples outside `0..=1` and
/// clamps none of them.
fn to_output(
    planes: &[Vec<f32>],
    colour: Colour,
    w: usize,
    h: usize,
    threads: usize,
) -> (Vec<f32>, u64) {
    let ch = planes.len();
    let mut out = vec![0f32; w * h * ch];
    const G_CB: f64 = 0.114 * 1.772 / 0.587;
    const G_CR: f64 = 0.299 * 1.402 / 0.587;
    let counts = par::map_runs(&mut out, ch, threads, |first, run| {
        let mut outside = 0u64;
        for (k, px) in run.chunks_exact_mut(ch).enumerate() {
            let at = first + k;
            match colour {
                Colour::YCbCr => {
                    let y = planes[0][at] as f64;
                    let cb = planes[1][at] as f64 - 128.0;
                    let cr = planes[2][at] as f64 - 128.0;
                    px[0] = ((y + 1.402 * cr) / 255.0) as f32;
                    px[1] = ((y - G_CB * cb - G_CR * cr) / 255.0) as f32;
                    px[2] = ((y + 1.772 * cb) / 255.0) as f32;
                }
                Colour::Rgb | Colour::Grey => {
                    for (c, v) in px.iter_mut().enumerate() {
                        *v = (planes[c][at] as f64 / 255.0) as f32;
                    }
                }
            }
            outside += px.iter().filter(|v| !(0.0..=1.0).contains(*v)).count() as u64;
        }
        outside
    });
    (out, counts.into_iter().sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_float_transform_pair_is_orthonormal() {
        let m = basis();
        let mut block = [0f32; 64];
        for (i, v) in block.iter_mut().enumerate() {
            *v = ((i * 37) % 255) as f32 - 128.0;
        }
        let mut coef = [0f32; 64];
        let mut back = [0f32; 64];
        fdct(&m, &block, &mut coef);
        idct(&m, &coef, &mut back);
        for (a, b) in block.iter().zip(&back) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
        // A flat block of 1 has DC 8 (JPEG's scale) and nothing else.
        fdct(&m, &[1.0; 64], &mut coef);
        assert!((coef[0] - 8.0).abs() < 1e-5);
        assert!(coef[1..].iter().all(|c| c.abs() < 1e-5));
    }

    /// A 257×131 test card: gradients, a hard edge and a hash texture, so
    /// every frequency and every partial block is exercised.
    fn card() -> Vec<u8> {
        let (w, h) = (257usize, 131usize);
        let mut v = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let hash = ((x * 7919 + y * 104_729) % 97) as u8;
                let edge = if x > 101 { 90 } else { 0 };
                v.extend_from_slice(&[
                    (x as u8).wrapping_add(hash / 4),
                    ((y * 2) as u8).wrapping_add(edge),
                    ((x + y) as u8 / 2).wrapping_add(hash / 3),
                ]);
            }
        }
        v
    }

    /// The exact float decode's planes against libjpeg-turbo's own planar
    /// output (`tj3DecompressToYUV8`, before upsampling and colour
    /// conversion): within one code value everywhere, which is what an
    /// accurate integer IDCT promises against the exact transform.
    #[test]
    fn the_float_planes_are_libjpegs_planes_within_one_code_value() {
        let pixels = card();
        for subsamp in [
            turbojpeg::Subsamp::None,
            turbojpeg::Subsamp::Sub2x1,
            turbojpeg::Subsamp::Sub2x2,
            turbojpeg::Subsamp::Sub1x2,
            turbojpeg::Subsamp::Gray,
        ] {
            let jpeg = turbojpeg::compress(
                turbojpeg::Image {
                    pixels: &pixels[..],
                    width: 257,
                    pitch: 257 * 3,
                    height: 131,
                    format: turbojpeg::PixelFormat::RGB,
                },
                75,
                subsamp,
            )
            .unwrap()
            .to_vec();
            let frame = walk(&jpeg).unwrap();
            let hmax = frame.components.iter().map(|c| c.h).max().unwrap() as usize;
            let vmax = frame.components.iter().map(|c| c.v).max().unwrap() as usize;
            let planes: Vec<Plane> = frame
                .components
                .iter()
                .map(|c| {
                    let dw = (257 * c.h as usize).div_ceil(hmax);
                    let dh = (131 * c.v as usize).div_ceil(vmax);
                    Plane {
                        wib: dw.div_ceil(8),
                        hib: dh.div_ceil(8),
                        dw,
                        dh,
                        rh: hmax / c.h as usize,
                        rv: vmax / c.v as usize,
                        table: c.table.unwrap(),
                    }
                })
                .collect();
            let coefs = read_coefficients(&jpeg, &planes).unwrap();

            let len = turbojpeg::yuv_pixels_len(257, 1, 131, subsamp).unwrap();
            let mut yuv = vec![0u8; len];
            turbojpeg::Decompressor::new()
                .unwrap()
                .decompress_to_yuv(
                    &jpeg,
                    turbojpeg::YuvImage {
                        pixels: &mut yuv[..],
                        width: 257,
                        align: 1,
                        height: 131,
                        subsamp,
                    },
                )
                .unwrap();
            let mut offset = 0usize;
            for (ci, (plane, q)) in planes.iter().zip(&coefs).enumerate() {
                // SAFETY: pure functions of their integer arguments.
                let (pw, ph) = unsafe {
                    (
                        raw::tj3YUVPlaneWidth(ci as c_int, 257, subsamp as c_int) as usize,
                        raw::tj3YUVPlaneHeight(ci as c_int, 131, subsamp as c_int) as usize,
                    )
                };
                let x = crop(
                    &solve(q, plane, 0, 0.0, 0.0, 2, Cancel::NONE).unwrap(),
                    plane.wib * 8,
                    plane.dw,
                    plane.dh,
                );
                let mut worst = 0i32;
                for y in 0..plane.dh {
                    for xx in 0..plane.dw {
                        let ours = x[y * plane.dw + xx].clamp(0.0, 255.0).round() as i32;
                        let theirs = yuv[offset + y * pw + xx] as i32;
                        worst = worst.max((ours - theirs).abs());
                    }
                }
                assert!(worst <= 1, "{subsamp:?} component {ci}: {worst}");
                offset += pw * ph;
            }
        }
    }

    #[test]
    fn fancy_doubling_is_the_triangle_filter_with_replicated_edges() {
        let mut out = [0f32; 6];
        double_line(&[0.0, 4.0, 8.0], &mut out, true);
        assert_eq!(out, [0.0, 1.0, 3.0, 5.0, 7.0, 8.0]);
        double_line(&[0.0, 4.0, 8.0], &mut out, false);
        assert_eq!(out, [0.0, 0.0, 4.0, 4.0, 8.0, 8.0]);
    }

    #[test]
    fn a_cancelled_solve_stops_before_its_first_iteration() {
        let plane = Plane {
            wib: 2,
            hib: 2,
            dw: 16,
            dh: 16,
            rh: 1,
            rv: 1,
            table: [4; 64],
        };
        let q = vec![0i16; 4 * 64];
        let token = crate::CancelToken::new();
        token.cancel();
        let cancel = Cancel::of(Some(&token));
        assert_eq!(
            solve(&q, &plane, 40, 0.5, 500.0, 1, cancel),
            Err(PixlError::Cancelled {
                stage: "enhance".into()
            })
        );
        // No iteration, nothing to stop: the exact float decode.
        assert!(solve(&q, &plane, 0, 0.5, 500.0, 1, cancel).is_ok());
    }
}
