//! Encapsulated PostScript: only the embedded preview is read.
//!
//! PIXL does not interpret PostScript (a language with loops, files and an
//! operating-system interface is not a picture format), so [`graph_from_eps`]
//! reads what an EPS file carries beside its program: the TIFF preview of a
//! DOS EPS binary header, or an `%%BeginPreview` bitmap (EPSI). The result is
//! that raster, as a `LayeredGraph` (output `image`), with a note that the
//! PostScript body was not drawn. A file with no readable preview is refused
//! by `data` with the reason; a WMF-only preview is refused naming it.

use std::collections::HashMap;
use std::sync::Arc;

use super::LowerBuilder;
use super::layered_files::{LayeredGraph, add_still, graph_from_tiff, no_meta};
use crate::error::PixlError;
use crate::graph::nodes::crop::Crop;
use crate::graph::nodes::document::canvas_rect;
use crate::graph::nodes::pipeline::SourceColour;
use crate::graph::{NodeKind, Uid};
use crate::image::Image;
use crate::limits::{Cap, Limits};
use crate::request::Depth;

const DOS_MAGIC: [u8; 4] = [0xC5, 0xD0, 0xD3, 0xC6];

fn le(data: &[u8], at: usize) -> Option<usize> {
    data.get(at..)?
        .first_chunk()
        .map(|b| u32::from_le_bytes(*b) as usize)
}

/// `[offset, length]` of a section of the DOS header, checked against the file.
fn section(data: &[u8], at: usize, what: &str) -> Result<Option<(usize, usize)>, PixlError> {
    let (Some(off), Some(len)) = (le(data, at), le(data, at + 4)) else {
        return Err(PixlError::invalid(
            "data",
            "a DOS EPS header shorter than 30 bytes",
        ));
    };
    if len == 0 {
        return Ok(None);
    }
    match off.checked_add(len) {
        Some(end) if end <= data.len() && off >= 30 => Ok(Some((off, len))),
        _ => Err(PixlError::invalid(
            "data",
            format!("the DOS EPS header's {what} section lies outside the file"),
        )),
    }
}

/// An EPS file's preview as a graph. `colour` states the preview's colour
/// (a TIFF preview has no ICC profile); `limits` caps the picture before its
/// buffer; ids derive from `namespace`.
pub fn graph_from_eps(
    data: &[u8],
    colour: &SourceColour,
    limits: Option<&Limits>,
    namespace: Uid,
) -> Result<LayeredGraph, PixlError> {
    const BODY: &str =
        "the PostScript program is not interpreted: only the file's preview raster is drawn";
    if data.starts_with(&DOS_MAGIC) {
        let ps = section(data, 4, "PostScript")?;
        if let Some((off, len)) = section(data, 20, "TIFF preview")? {
            let mut g = graph_from_tiff(&data[off..off + len], colour, limits, namespace)?;
            g.notes.push(format!(
                "{BODY} ({} bytes of PostScript)",
                ps.map_or(0, |p| p.1)
            ));
            return Ok(g);
        }
        if section(data, 12, "WMF preview")?.is_some() {
            return Err(PixlError::invalid(
                "data",
                "this EPS's only preview is a Windows metafile (WMF), which is not read; re-export the EPS with a TIFF preview, or as PDF or SVG",
            ));
        }
        return Err(PixlError::invalid(
            "data",
            "this DOS EPS has no preview section; PIXL does not interpret PostScript: export a PDF or SVG",
        ));
    }
    if !data.starts_with(b"%!PS-Adobe") {
        return Err(PixlError::invalid(
            "data",
            "not an EPS file (no DOS binary header, no %!PS-Adobe line)",
        ));
    }
    let image = epsi_preview(data, Cap::new(limits, "limits"))?.ok_or_else(|| {
        PixlError::invalid(
            "data",
            "this EPS carries no preview (no DOS binary TIFF, no %%BeginPreview bitmap); PIXL does not interpret PostScript: export a PDF or SVG",
        )
    })?;
    let mut b = LowerBuilder::new(namespace);
    let mut stills = HashMap::new();
    let (w, h) = (image.width, image.height);
    let still = add_still(image, "preview", colour, &mut b, &mut stills)?;
    let framed = b.add(
        "crop",
        NodeKind::Crop(Crop {
            rect: canvas_rect([w, h]),
        }),
        &[("image", still)],
        Vec::new(),
    );
    Ok(LayeredGraph {
        graph: b.finish(&[("image", framed)]),
        stills: stills
            .into_iter()
            .map(|(k, v)| (k, Arc::clone(&v)))
            .collect(),
        notes: vec![BODY.to_string()],
    })
}

/// The `%%BeginPreview: width height depth lines` bitmap: hex rows behind
/// `%` comment marks, depth 1, 2, 4 or 8, 1 meaning 0 = black.
fn epsi_preview(data: &[u8], cap: Cap<'_>) -> Result<Option<Image>, PixlError> {
    let text = String::from_utf8_lossy(&data[..data.len().min(32 * 1024 * 1024)]);
    let mut lines = text.lines();
    let Some(head) = lines.find_map(|l| l.strip_prefix("%%BeginPreview:")) else {
        return Ok(None);
    };
    let f: Vec<usize> = head
        .split_whitespace()
        .filter_map(|t| t.parse().ok())
        .collect();
    let [w, h, depth, _] = f[..] else {
        return Err(PixlError::invalid(
            "data",
            "%%BeginPreview does not state width height depth lines",
        ));
    };
    if w == 0
        || h == 0
        || ![1, 2, 4, 8].contains(&depth)
        || w > u32::MAX as usize
        || h > u32::MAX as usize
    {
        return Err(PixlError::invalid(
            "data",
            "%%BeginPreview states a size or depth this reader does not take (depth 1, 2, 4 or 8)",
        ));
    }
    cap.check(w as u64, h as u64)?;
    let mut bits: Vec<u8> = Vec::new();
    for l in lines {
        if l.starts_with("%%EndPreview") {
            break;
        }
        let row = l.trim_start_matches('%').trim();
        bits.extend(
            row.bytes()
                .filter_map(|c| (c as char).to_digit(16).map(|d| d as u8)),
        );
    }
    let row_nibbles = (w * depth).div_ceil(8) * 2;
    if bits.len() < row_nibbles.saturating_mul(h) {
        return Err(PixlError::invalid(
            "data",
            "the %%BeginPreview bitmap is shorter than its stated size",
        ));
    }
    let max = (1u32 << depth) - 1;
    let mut samples = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = &bits[y * row_nibbles..(y + 1) * row_nibbles];
        for x in 0..w {
            let bit = x * depth;
            let byte = row[bit / 8 * 2] << 4 | row[bit / 8 * 2 + 1];
            let v = u32::from(byte >> (8 - depth - bit % 8)) & max;
            samples.push((v * 255 / max) as u8);
        }
    }
    Ok(Some(Image {
        width: w as u32,
        height: h as u32,
        channels: 1,
        depth: Depth::Eight,
        data: samples,
        meta: no_meta(),
    }))
}
