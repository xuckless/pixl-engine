//! AI remove: the hole filled by an inpainting model.
//!
//! The model is shown a crop of the frame around the hole — the hole's box
//! grown by `context` times its longer side on every side, then to the
//! grid's aspect when the grid is fixed, kept inside the frame (planned in
//! `plan_geometry`) — and only the hole of its answer is kept:
//!
//! 1. the crop, moved from the working space into the model's space
//!    (clipped into `0..=1`, counted), a grey picture as three equal
//!    channels;
//! 2. resized onto the grid's content rectangle with the model's kernel
//!    (clipped again), a letterbox filled;
//! 3. the mask: a grid pixel is `hole` when any pixel of the crop it covers
//!    has coverage above 0, `keep` otherwise;
//! 4. one run of the model;
//! 5. its answer cut to the content, resized back to the crop with the same
//!    kernel, clamped into `0..=1` (counted), averaged back to one channel
//!    for grey, and moved back into the working space.
//!
//! The step then blends it into the hole as every step does. The model's
//! answer is a function of the crop alone, so a region renders it exactly
//! as the full frame does.

use std::time::Instant;

use super::{ModelMoves, RemoveReport};
use crate::ai::inpaint::{Inpainter, InpainterRef};
use crate::ai::segment::SegmentFit;
use crate::ai::session::Sessions;
use crate::cancel::Cancel;
use crate::color::apply::clamp_unit;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::framing::Window;
use crate::resize;

/// The model's answer for every hole cell (`ch` values each, working
/// space), and the report.
#[expect(clippy::too_many_arguments)]
pub(crate) fn remove(
    buf: &[f32],
    ch: usize,
    window: &Window,
    crop: MaskBounds,
    cells: &[(u32, u32, f32)],
    model: &InpainterRef,
    moves: &ModelMoves,
    field: &str,
    threads: usize,
    cancel: Cancel,
    sessions: Sessions,
) -> Result<(Vec<f32>, RemoveReport), PixlError> {
    let (cw, chh) = (crop.width as usize, crop.height as usize);
    // The crop, in the model's space.
    let mut pixels = Vec::with_capacity(cw * chh * ch);
    for y in crop.y..crop.y + crop.height {
        let i =
            ((y - window.y) as usize * window.width as usize + (crop.x - window.x) as usize) * ch;
        pixels.extend_from_slice(&buf[i..i + cw * ch]);
    }
    moves.into.apply(&mut pixels, threads)?;
    let mut rgb = if ch == 1 {
        pixels.iter().flat_map(|&v| [v, v, v]).collect()
    } else {
        pixels
    };
    let mut input_clipped = clamp_unit(&mut rgb, threads);

    // The hole on the crop, and its running count for the grid's mask.
    let mut count = vec![0u32; (cw + 1) * (chh + 1)];
    {
        let mut hole = vec![0u32; cw * chh];
        for &(x, y, _) in cells {
            hole[(y - crop.y) as usize * cw + (x - crop.x) as usize] = 1;
        }
        for j in 0..chh {
            let mut row = 0u32;
            for i in 0..cw {
                row += hole[j * cw + i];
                count[(j + 1) * (cw + 1) + i + 1] = count[j * (cw + 1) + i + 1] + row;
            }
        }
    }
    let covered = |x0: usize, y0: usize, x1: usize, y1: usize| {
        count[y1 * (cw + 1) + x1] + count[y0 * (cw + 1) + x0]
            - count[y0 * (cw + 1) + x1]
            - count[y1 * (cw + 1) + x0]
    };

    // Onto the grid.
    let geo = crate::ai::grid::geometry(model.size, model.fit, crop.width, crop.height);
    let ct = geo.content;
    let mut content = resize::resize_f32(
        rgb,
        crop.width,
        crop.height,
        3,
        ct.width,
        ct.height,
        model.resampler,
        threads,
    )?;
    input_clipped += clamp_unit(&mut content, threads);
    let (gw, gh) = (geo.gw as usize, geo.gh as usize);
    let fill = match model.fit {
        SegmentFit::Letterbox { fill, .. } => [fill.r, fill.g, fill.b],
        SegmentFit::Stretch => [0.0; 3],
    };
    let mut grid: Vec<f32> = (0..gw * gh).flat_map(|_| fill).collect();
    let mut mask = vec![false; gw * gh];
    let (ctw, cth) = (ct.width as usize, ct.height as usize);
    for j in 0..cth {
        let row = (ct.y as usize + j) * gw + ct.x as usize;
        grid[row * 3..(row + ctw) * 3].copy_from_slice(&content[j * ctw * 3..(j + 1) * ctw * 3]);
        let y0 = (j as f64 * chh as f64 / cth as f64).floor() as usize;
        let y1 = (((j + 1) as f64 * chh as f64 / cth as f64).ceil() as usize).clamp(y0 + 1, chh);
        for i in 0..ctw {
            let x0 = (i as f64 * cw as f64 / ctw as f64).floor() as usize;
            let x1 = (((i + 1) as f64 * cw as f64 / ctw as f64).ceil() as usize).clamp(x0 + 1, cw);
            mask[row + i] = covered(x0, y0, x1, y1) > 0;
        }
    }
    drop(content);
    let hole_grid_pixels = mask.iter().filter(|&&m| m).count() as u64;

    cancel.check("retouch")?;
    let mut inpainter = Inpainter::load(model, &format!("{field}.model"), sessions, cancel)?;
    let started = Instant::now();
    let (answer, mut output_clamped) = inpainter.run(&grid, &mask, gw, gh, cancel)?;
    let run_ms = started.elapsed().as_millis() as u64;
    let loaded = inpainter.loaded.clone();
    drop(inpainter);
    cancel.check("retouch")?;

    // Back to the crop, and into the working space.
    let mut cut = Vec::with_capacity(ctw * cth * 3);
    for j in 0..cth {
        let row = (ct.y as usize + j) * gw + ct.x as usize;
        cut.extend_from_slice(&answer[row * 3..(row + ctw) * 3]);
    }
    let mut back = resize::resize_f32(
        cut,
        ct.width,
        ct.height,
        3,
        crop.width,
        crop.height,
        model.resampler,
        threads,
    )?;
    output_clamped += clamp_unit(&mut back, threads);
    let mut back = if ch == 1 {
        back.as_chunks::<3>()
            .0
            .iter()
            .map(|p| ((p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0) as f32)
            .collect()
    } else {
        back
    };
    moves.out.apply(&mut back, threads)?;
    let values = cells
        .iter()
        .flat_map(|&(x, y, _)| {
            let i = ((y - crop.y) as usize * cw + (x - crop.x) as usize) * ch;
            back[i..i + ch].to_vec()
        })
        .collect();
    Ok((
        values,
        RemoveReport {
            model: loaded.ran,
            model_space: model.space_name().to_string(),
            crop,
            grid_width: geo.gw,
            grid_height: geo.gh,
            content: ct,
            hole_grid_pixels,
            input_clipped,
            output_clamped,
            load_ms: loaded.load_ms,
            session_wait_ms: loaded.wait_ms,
            run_ms,
        },
    ))
}
