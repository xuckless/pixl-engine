//! GIF decoding (87a/89a), still-image semantics.
//!
//! This decoder reads one picture, so an animated GIF decodes as its **final
//! composited frame**: every frame is drawn onto a logical-screen canvas
//! honouring its Graphic Control Extension (transparent colour index —
//! those pixels are not drawn — and disposal method, applied before the
//! next frame: 0/1 leave the canvas, 2 restores the frame's rectangle to
//! transparent, 3 restores the canvas to its state before that frame).
//! The disposal of the last frame has no next frame to affect and is not
//! applied. A single-frame GIF is that frame.
//!
//! Output is 8-bit RGBA when the final frame's GCE declares a transparent
//! colour index, else RGB (the canvas alpha is dropped). Delay times are
//! ignored — a still decode has no clock. GIF carries no ICC/EXIF, so the
//! meta is default. Everything else (extensions other than the GCE) is
//! stepped over by its sub-block chain.

use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::Meta;
use crate::request::{Depth, InputFormat};

const FORMAT: InputFormat = InputFormat::Gif;
/// The most frames one GIF may carry. A file past this is an animation a
/// host should stream, not a still decoder's canvas history; refusing here
/// bounds `decode_gif_frames`' frame table before any frame is kept.
const MAX_FRAMES: usize = 10_000;

fn err(detail: impl std::fmt::Display) -> PixlError {
    PixlError::decode(FORMAT, detail)
}

struct Reader<'a> {
    at: crate::bytes::Cursor<'a>,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Reader {
            at: crate::bytes::Cursor::new(data),
        }
    }

    fn remaining(&self) -> usize {
        self.at.remaining()
    }

    fn bytes(&mut self, n: usize, what: &str) -> Result<&'a [u8], PixlError> {
        let pos = self.at.pos();
        let remaining = self.at.remaining();
        if let Some(out) = self.at.take(n) {
            return Ok(out);
        }
        if pos.checked_add(n).is_none() {
            Err(err(format!(
                "truncated GIF: {what} needs {n} bytes, size overflows"
            )))
        } else {
            Err(err(format!(
                "truncated GIF: {what} needs {n} bytes at offset {pos}, only {remaining} remain"
            )))
        }
    }

    fn u8(&mut self, what: &str) -> Result<u8, PixlError> {
        Ok(self.bytes(1, what)?[0])
    }

    fn u16le(&mut self, what: &str) -> Result<u16, PixlError> {
        let b = self.bytes(2, what)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    /// A sub-block chain: size byte then that many bytes, ending at 0.
    /// Returns the concatenated payload.
    fn subblocks(&mut self, what: &str) -> Result<Vec<u8>, PixlError> {
        let mut out = Vec::new();
        loop {
            let n = self.u8(what)? as usize;
            if n == 0 {
                return Ok(out);
            }
            out.extend_from_slice(self.bytes(n, what)?);
        }
    }

    fn skip_subblocks(&mut self, what: &str) -> Result<(), PixlError> {
        loop {
            let n = self.u8(what)? as usize;
            if n == 0 {
                return Ok(());
            }
            self.bytes(n, what)?;
        }
    }
}

fn meta() -> Meta {
    Meta {
        exif: None,
        icc: None,
        xmp: None,
        cicp: None,
        iptc: None,
        peak_nits: None,
        frame_average_nits: None,
        linear_hdr: false,
        chroma_siting: None,
        camera_planes: None,
    }
}

struct Header {
    width: u16,
    height: u16,
    gct: Option<Vec<[u8; 3]>>,
}

fn palette(r: &mut Reader<'_>, size_code: u8) -> Result<Vec<[u8; 3]>, PixlError> {
    let entries = 1usize << (size_code + 1);
    let bytes = r.bytes(entries * 3, "a colour table")?;
    Ok(bytes
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| [c[0], c[1], c[2]])
        .collect())
}

fn parse_header(r: &mut Reader<'_>) -> Result<Header, PixlError> {
    let sig = r.bytes(6, "the GIF header")?;
    if sig != b"GIF87a" && sig != b"GIF89a" {
        return Err(err(format!(
            "bad signature {:?}: a GIF starts with \"GIF87a\" or \"GIF89a\"",
            String::from_utf8_lossy(sig)
        )));
    }
    let width = r.u16le("the logical screen width")?;
    let height = r.u16le("the logical screen height")?;
    let packed = r.u8("the logical screen descriptor")?;
    r.bytes(2, "the background colour and aspect bytes")?;
    if width == 0 || height == 0 {
        return Err(err(format!(
            "logical screen dimensions {width}x{height}: a GIF is at least 1x1"
        )));
    }
    let gct = if packed & 0x80 != 0 {
        Some(palette(r, packed & 0x07)?)
    } else {
        None
    };
    Ok(Header { width, height, gct })
}

/// One frame's Graphic Control Extension facts.
#[derive(Clone, Copy)]
struct Gce {
    disposal: u8,
    transparent: Option<u8>,
    /// How long the frame shows, in hundredths of a second.
    delay_cs: u16,
}

/// The walk both probe and decode share: block introducers in order.
/// `on_image` is called per image descriptor with its geometry, whether
/// it is interlaced, the colour table in force (local else global), the
/// GCE that applies to it, the LZW minimum code size and the raw
/// compressed bytes — or, for probe (`collect = false`), `None` bytes
/// because the sub-blocks were only stepped over.
fn walk<F>(data: &[u8], collect: bool, mut on_image: F) -> Result<(u16, u16), PixlError>
where
    F: FnMut(FrameInfo<'_>) -> Result<(), PixlError>,
{
    let mut r = Reader::new(data);
    let header = parse_header(&mut r)?;
    let (width, height) = (header.width, header.height);
    let mut gce: Option<Gce> = None;
    let mut frames = 0usize;
    loop {
        if r.remaining() == 0 {
            break;
        }
        match r.u8("a block introducer")? {
            0x3B => break, // trailer
            0x21 => {
                // Extension: label, then a sub-block chain. The Graphic
                // Control Extension (0xF9) is read; the rest (comment,
                // application, plain text) are stepped over.
                let label = r.u8("an extension label")?;
                if label == 0xF9 {
                    let block = r.subblocks("the graphic control extension")?;
                    if block.len() != 4 {
                        return Err(err(format!(
                            "graphic control extension is {} bytes, not 4",
                            block.len()
                        )));
                    }
                    // Block: packed fields, delay u16, transparent index.
                    gce = Some(Gce {
                        disposal: (block[0] >> 2) & 0x07,
                        transparent: (block[0] & 1 != 0).then_some(block[3]),
                        delay_cs: u16::from_le_bytes([block[1], block[2]]),
                    });
                } else {
                    r.skip_subblocks("an extension")?;
                }
            }
            0x2C => {
                let left = r.u16le("an image left offset")?;
                let top = r.u16le("an image top offset")?;
                let fw = r.u16le("an image width")?;
                let fh = r.u16le("an image height")?;
                let packed = r.u8("an image descriptor")?;
                if fw == 0 || fh == 0 {
                    return Err(err(format!(
                        "image dimensions {fw}x{fh}: a GIF image is at least 1x1"
                    )));
                }
                let table = if packed & 0x80 != 0 {
                    Some(palette(&mut r, packed & 0x07)?)
                } else {
                    None
                };
                let min_code = r.u8("the LZW minimum code size")?;
                let compressed = if collect {
                    r.subblocks("an image's compressed data")?
                } else {
                    r.skip_subblocks("an image's compressed data")?;
                    Vec::new()
                };
                frames += 1;
                if frames > MAX_FRAMES {
                    return Err(err(format!(
                        "more than {MAX_FRAMES} frames — split or stream the animation"
                    )));
                }
                on_image(FrameInfo {
                    left,
                    top,
                    width: fw,
                    height: fh,
                    interlaced: packed & 0x40 != 0,
                    local_table: table,
                    global_table: &header.gct,
                    gce: gce.take(),
                    min_code,
                    compressed: &compressed,
                })?;
            }
            other => {
                return Err(err(format!(
                    "unknown block introducer 0x{other:02X}: expected 0x2C (image), 0x21 (extension) or 0x3B (trailer)"
                )));
            }
        }
    }
    if frames == 0 {
        return Err(err("a GIF with no image descriptor"));
    }
    Ok((width, height))
}

struct FrameInfo<'a> {
    left: u16,
    top: u16,
    width: u16,
    height: u16,
    interlaced: bool,
    local_table: Option<Vec<[u8; 3]>>,
    global_table: &'a Option<Vec<[u8; 3]>>,
    gce: Option<Gce>,
    min_code: u8,
    compressed: &'a [u8],
}

/// GIF LZW: variable-width codes (minimum code size + 1 up to 12 bits),
/// LSB-first packed. The clear code resets the dictionary; the
/// KwKwK case (a code naming the entry the decoder is about to add)
/// expands to the previous string plus its first symbol.
fn lzw_decode(data: &[u8], min_code: u8, expected: usize) -> Result<Vec<u8>, PixlError> {
    if !(2..=8).contains(&min_code) {
        return Err(err(format!(
            "LZW minimum code size {min_code}: GIF writes 2 to 8"
        )));
    }
    let clear = 1u32 << min_code;
    let eoi = clear + 1;
    let mut prefix = vec![-1i32; 4096];
    let mut suffix = vec![0u8; 4096];
    for (i, s) in suffix[..clear as usize].iter_mut().enumerate() {
        *s = i as u8;
    }
    let mut next = eoi + 1;
    let mut code_size = min_code as u32 + 1;
    let mut prev: Option<u32> = None;
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|_| err("not enough memory for the decoded GIF image"))?;

    // LSB-first bit reader over `data`.
    let mut bit_pos = 0usize;
    let mut read_code = |size: u32| -> Option<u32> {
        let mut value = 0u32;
        for i in 0..size {
            let at = bit_pos + i as usize;
            let byte = *data.get(at / 8)?;
            value |= u32::from((byte >> (at % 8)) & 1) << i;
        }
        bit_pos += size as usize;
        Some(value)
    };

    let entry_bytes = |code: u32, prefix: &[i32], suffix: &[u8]| -> Vec<u8> {
        let mut stack = Vec::new();
        let mut c = code as i32;
        while c >= 0 {
            stack.push(suffix[c as usize]);
            c = prefix[c as usize];
        }
        stack.reverse();
        stack
    };

    while out.len() < expected {
        let Some(code) = read_code(code_size) else {
            return Err(err(format!(
                "LZW data ended after {} of {expected} pixels",
                out.len()
            )));
        };
        if code == clear {
            next = eoi + 1;
            code_size = min_code as u32 + 1;
            prev = None;
            continue;
        }
        if code == eoi {
            break;
        }
        if code > next {
            return Err(err(format!(
                "LZW code {code} exceeds the dictionary's next code {next}"
            )));
        }
        let entry: Vec<u8> = if code == next {
            // KwKwK: the string is the previous string plus its first symbol.
            let Some(p) = prev else {
                return Err(err("LZW KwKwK code with no previous string"));
            };
            let mut e = entry_bytes(p, &prefix, &suffix);
            let first = e[0];
            e.push(first);
            e
        } else {
            entry_bytes(code, &prefix, &suffix)
        };
        if entry.is_empty() {
            return Err(err(format!("LZW code {code} has no string")));
        }
        if out.len() + entry.len() > expected {
            return Err(err(format!(
                "LZW data decodes past the declared {} pixels",
                expected
            )));
        }
        let first = entry[0];
        out.extend_from_slice(&entry);
        if let Some(p) = prev
            && next < 4096
        {
            prefix[next as usize] = p as i32;
            suffix[next as usize] = first;
            next += 1;
            if next == (1u32 << code_size) && code_size < 12 {
                code_size += 1;
            }
        }
        prev = Some(code);
    }
    Ok(out)
}

/// Undo GIF interlacing: rows arrive in the order the passes visit them
/// (offset, step) = (0,8), (4,8), (2,4), (1,2).
fn deinterlace(indices: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; indices.len()];
    let mut src_row = 0usize;
    for (start, step) in [(0usize, 8usize), (4, 8), (2, 4), (1, 2)] {
        let mut row = start;
        while row < height {
            let from = src_row * width;
            let to = row * width;
            out[to..to + width].copy_from_slice(&indices[from..from + width]);
            src_row += 1;
            row += step;
        }
    }
    out
}

pub(crate) fn decode_gif_capped(data: &[u8], cap: Cap<'_>) -> Result<Image, PixlError> {
    let done = composite_frames(data, cap, |_, _| Ok(()))?;
    let (data_out, channels) = if done.final_transparent {
        (done.canvas, 4u8)
    } else {
        let mut rgb = Vec::with_capacity((done.width as usize) * (done.height as usize) * 3);
        for px in done.canvas.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[..3]);
        }
        (rgb, 3u8)
    };
    super::complete(
        Image {
            width: u32::from(done.width),
            height: u32::from(done.height),
            channels,
            depth: Depth::Eight,
            data: data_out,
            meta: meta(),
        },
        FORMAT,
    )
}

/// One displayed frame of an animated GIF: the logical screen as it stands
/// once the frame is drawn (earlier frames' disposal applied), 8-bit RGBA,
/// and how long it shows.
pub(crate) struct GifFrame {
    pub image: Image,
    /// Hundredths of a second, as the file states (0 when it states none).
    pub delay_cs: u16,
}

/// Every frame of a GIF as it is displayed, in order. The cap is checked
/// from the header before any canvas is allocated.
///
/// Every frame is held at once, so the frames' pixels together are held to
/// `max_pixels`, each before it is copied: a few KB of LZW is a whole screen.
pub(crate) fn decode_gif_frames(data: &[u8], cap: Cap<'_>) -> Result<Vec<GifFrame>, PixlError> {
    let header = parse_header(&mut Reader::new(data))?;
    let screen = (u64::from(header.width), u64::from(header.height));
    let mut frames = Vec::new();
    let done = composite_frames(data, cap, |canvas, shown| {
        cap.check_together(screen.0, screen.1, frames.len() as u64 + 1)?;
        frames.push((canvas.to_vec(), shown.delay_cs));
        Ok(())
    })?;
    let size = (u32::from(done.width), u32::from(done.height));
    frames
        .into_iter()
        .map(|(rgba, delay_cs)| {
            super::complete(
                Image {
                    width: size.0,
                    height: size.1,
                    channels: 4,
                    depth: Depth::Eight,
                    data: rgba,
                    meta: meta(),
                },
                FORMAT,
            )
            .map(|image| GifFrame { image, delay_cs })
        })
        .collect()
}

/// The logical screen after the last frame is drawn.
struct Composited {
    width: u16,
    height: u16,
    /// RGBA, straight alpha.
    canvas: Vec<u8>,
    /// Whether the last frame's GCE declares a transparent index.
    final_transparent: bool,
}

/// Draw every frame onto the logical screen, honouring each frame's
/// disposal before the next draws; `on_frame` sees the screen right after
/// each frame is drawn, with that frame's GCE.
fn composite_frames(
    data: &[u8],
    cap: Cap<'_>,
    mut on_frame: impl FnMut(&[u8], Gce) -> Result<(), PixlError>,
) -> Result<Composited, PixlError> {
    // The cap is checked from the header before any canvas is allocated.
    let mut probe_reader = Reader::new(data);
    let header = parse_header(&mut probe_reader)?;
    cap.check(u64::from(header.width), u64::from(header.height))?;

    let canvas_len = (header.width as usize)
        .checked_mul(header.height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| err("the logical screen size overflows memory"))?;
    let mut canvas = vec![0u8; canvas_len];
    let cw = header.width as usize;
    let ch = header.height as usize;

    // The previous frame's disposal, applied before the next frame draws.
    struct Pending {
        /// The canvas bytes the frame covers, clipped to the screen, row by row.
        rows: Vec<std::ops::Range<usize>>,
        disposal: u8,
        /// Those bytes as they stood before the frame (disposal 3 only).
        snapshot: Option<Vec<u8>>,
    }
    let mut pending: Option<Pending> = None;
    let mut final_transparent = false;
    let mut frame_count = 0usize;

    let (width, height) = walk(data, true, |frame| {
        frame_count += 1;
        // Apply the previous frame's disposal.
        if let Some(done) = pending.take() {
            match done.disposal {
                2 => {
                    for row in done.rows {
                        canvas[row].fill(0);
                    }
                }
                3 => {
                    if let Some(snap) = done.snapshot {
                        let mut at = 0;
                        for row in done.rows {
                            let n = row.len();
                            canvas[row].copy_from_slice(&snap[at..at + n]);
                            at += n;
                        }
                    }
                }
                _ => {}
            }
        }

        cap.check(u64::from(frame.width), u64::from(frame.height))?;
        let expected = (frame.width as usize)
            .checked_mul(frame.height as usize)
            .ok_or_else(|| err("a frame's pixel count overflows memory"))?;
        let mut indices = lzw_decode(frame.compressed, frame.min_code, expected)?;
        if indices.len() < expected {
            return Err(err(format!(
                "LZW data decodes to {} pixels, the frame declares {expected}",
                indices.len()
            )));
        }
        if frame.interlaced {
            indices = deinterlace(&indices, frame.width as usize, frame.height as usize);
        }
        let table = frame
            .local_table
            .as_ref()
            .or(frame.global_table.as_ref())
            .ok_or_else(|| {
                err("an image with no colour table: GIF frames need a local or global palette")
            })?;
        let gce = frame.gce.unwrap_or(Gce {
            disposal: 0,
            transparent: None,
            delay_cs: 0,
        });
        // Disposal 3 needs the canvas as it stands before this frame.
        let (left, top) = (frame.left as usize, frame.top as usize);
        let (x0, x1) = (left.min(cw), (left + frame.width as usize).min(cw));
        let rows: Vec<_> = (top..(top + frame.height as usize).min(ch))
            .map(|y| (y * cw + x0) * 4..(y * cw + x1) * 4)
            .collect();
        let snapshot = (gce.disposal == 3).then(|| {
            rows.iter()
                .flat_map(|row| canvas[row.clone()].iter().copied())
                .collect()
        });
        let transparent = gce.transparent;
        for y in 0..frame.height as usize {
            let cy = frame.top as usize + y;
            if cy >= ch {
                continue;
            }
            for x in 0..frame.width as usize {
                let cx = frame.left as usize + x;
                if cx >= cw {
                    continue;
                }
                let index = indices[y * frame.width as usize + x];
                if transparent == Some(index) {
                    continue;
                }
                let Some(rgb) = table.get(index as usize) else {
                    return Err(err(format!(
                        "colour index {index} exceeds the palette's {} entries",
                        table.len()
                    )));
                };
                let at = (cy * cw + cx) * 4;
                canvas[at] = rgb[0];
                canvas[at + 1] = rgb[1];
                canvas[at + 2] = rgb[2];
                canvas[at + 3] = 255;
            }
        }
        pending = Some(Pending {
            rows,
            disposal: gce.disposal,
            snapshot,
        });
        final_transparent = transparent.is_some();
        on_frame(&canvas, gce)
    })?;
    debug_assert!(frame_count > 0);
    Ok(Composited {
        width,
        height,
        canvas,
        final_transparent,
    })
}

/// Geometry without decoding pixels: the logical screen's dimensions and
/// the channel count the decode would return (RGBA when the final
/// frame's GCE declares a transparent index, else RGB) — by walking the
/// block structure and stepping over the compressed data.
pub fn probe_gif(data: &[u8]) -> Result<(u32, u32, u8, Meta), PixlError> {
    let mut final_transparent = false;
    let (width, height) = walk(data, false, |frame| {
        final_transparent = frame.gce.is_some_and(|g| g.transparent.is_some());
        Ok(())
    })?;
    Ok((
        u32::from(width),
        u32::from(height),
        if final_transparent { 4 } else { 3 },
        meta(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::ColourSpaceRef;
    use crate::graph::Uid;
    use crate::graph::lower::layered_files::graph_from_gif;
    use crate::graph::nodes::pipeline::SourceColour;
    use crate::time::Time;

    /// `indices` as GIF LZW of literal codes only, after one clear code: the
    /// decoder still adds an entry per code, so the code width grows as
    /// GIF89a appendix F states, to 12 bits, and stays there (a deferred
    /// clear).
    fn lzw(indices: &[u8], min_code: u8) -> Vec<u8> {
        let clear = 1u32 << min_code;
        let (mut next, mut width) = (clear + 2, u32::from(min_code) + 1);
        let mut codes = vec![(clear, width)];
        for (i, &index) in indices.iter().enumerate() {
            codes.push((u32::from(index), width));
            if i > 0 && next < 4096 {
                next += 1;
                if next == 1 << width && width < 12 {
                    width += 1;
                }
            }
        }
        codes.push((clear + 1, width));
        let (mut out, mut acc, mut held) = (Vec::new(), 0u32, 0u32);
        for (code, width) in codes {
            acc |= code << held;
            held += width;
            while held >= 8 {
                out.push(acc as u8);
                acc >>= 8;
                held -= 8;
            }
        }
        if held > 0 {
            out.push(acc as u8);
        }
        out
    }

    const RED: [u8; 3] = [255, 0, 0];
    const GREEN: [u8; 3] = [0, 255, 0];
    const BLUE: [u8; 3] = [0, 0, 255];
    const WHITE: [u8; 3] = [255, 255, 255];
    const TABLE: [[u8; 3]; 4] = [RED, GREEN, BLUE, WHITE];

    #[derive(Default)]
    struct Frame {
        at: (u16, u16, u16, u16),
        indices: Vec<u8>,
        disposal: u8,
        transparent: Option<u8>,
        delay_cs: u16,
        local: Option<[[u8; 3]; 4]>,
        interlaced: bool,
    }

    /// A GIF89a with a four-colour global table.
    fn gif((width, height): (u16, u16), frames: &[Frame]) -> Vec<u8> {
        let mut out = b"GIF89a".to_vec();
        out.extend(width.to_le_bytes());
        out.extend(height.to_le_bytes());
        out.extend([0x81, 0, 0]);
        out.extend(TABLE.concat());
        for f in frames {
            out.extend([0x21, 0xF9, 4]);
            out.push(f.disposal << 2 | u8::from(f.transparent.is_some()));
            out.extend(f.delay_cs.to_le_bytes());
            out.extend([f.transparent.unwrap_or(0), 0, 0x2C]);
            for v in [f.at.0, f.at.1, f.at.2, f.at.3] {
                out.extend(v.to_le_bytes());
            }
            out.push((u8::from(f.local.is_some()) * 0x81) | (u8::from(f.interlaced) << 6));
            if let Some(local) = f.local {
                out.extend(local.concat());
            }
            out.push(2);
            for block in lzw(&f.indices, 2).chunks(255) {
                out.push(block.len() as u8);
                out.extend(block);
            }
            out.push(0);
        }
        out.push(0x3B);
        out
    }

    fn frame(at: (u16, u16, u16, u16), index: u8, disposal: u8) -> Frame {
        Frame {
            at,
            indices: vec![index; usize::from(at.2) * usize::from(at.3)],
            disposal,
            ..Frame::default()
        }
    }

    fn rgba(row: &[Option<[u8; 3]>]) -> Vec<u8> {
        row.iter()
            .flat_map(|p| p.map_or([0; 4], |c| [c[0], c[1], c[2], 255]))
            .collect()
    }

    /// GIF89a's disposal methods on a 3×1 screen: a red ground, then green
    /// over the middle pixel with each method, then blue on the right.
    #[test]
    fn each_disposal_leaves_the_screen_the_specification_states() {
        for (disposal, middle) in [
            (0, Some(GREEN)),
            (1, Some(GREEN)),
            (2, None),
            (3, Some(RED)),
        ] {
            let file = gif(
                (3, 1),
                &[
                    frame((0, 0, 3, 1), 0, 1),
                    Frame {
                        delay_cs: 7,
                        ..frame((1, 0, 1, 1), 1, disposal)
                    },
                    frame((2, 0, 1, 1), 2, 0),
                ],
            );
            let frames = decode_gif_frames(&file, Cap::NONE).unwrap();
            assert_eq!(frames[1].delay_cs, 7);
            assert_eq!(
                frames[1].image.data,
                rgba(&[Some(RED), Some(GREEN), Some(RED)])
            );
            assert_eq!(
                frames[2].image.data,
                rgba(&[Some(RED), middle, Some(BLUE)]),
                "disposal {disposal}"
            );
        }
    }

    /// Each frame is a clip lasting its delay in hundredths of a second, a
    /// delay of 0 lasting what the caller states.
    #[test]
    fn a_gif_graph_plays_each_frame_for_its_delay() {
        let file = gif(
            (1, 1),
            &[
                Frame {
                    delay_cs: 7,
                    ..frame((0, 0, 1, 1), 0, 0)
                },
                frame((0, 0, 1, 1), 1, 0),
            ],
        );
        let colour = SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        };
        let tenth = Time::new(1, 10).unwrap();
        let made = graph_from_gif(&file, &colour, tenth, None, Uid(1)).unwrap();
        assert_eq!(made.duration, Time::new(17, 100).unwrap());
        assert_eq!(made.content.notes.len(), 1);
        let mut shown: Vec<_> = made
            .content
            .stills
            .values()
            .map(|i| i.data.clone())
            .collect();
        shown.sort();
        assert_eq!(shown, [rgba(&[Some(GREEN)]), rgba(&[Some(RED)])]);
    }

    #[test]
    fn transparency_local_tables_and_clipping() {
        // The second frame hangs off the screen, keys its index 1 out and
        // reads its own table.
        let file = gif(
            (2, 2),
            &[
                frame((0, 0, 2, 2), 0, 1),
                Frame {
                    indices: vec![0, 1, 0, 1],
                    transparent: Some(1),
                    local: Some([BLUE, WHITE, RED, GREEN]),
                    ..frame((1, 1, 2, 2), 0, 3)
                },
            ],
        );
        let img = decode_gif_capped(&file, Cap::NONE).unwrap();
        assert_eq!(img.channels, 4);
        assert_eq!(
            img.data,
            rgba(&[Some(RED), Some(RED), Some(RED), Some(BLUE)])
        );
        assert_eq!(probe_gif(&file).unwrap().2, 4);
        let opaque = gif((2, 2), &[frame((0, 0, 2, 2), 3, 0)]);
        let img = decode_gif_capped(&opaque, Cap::NONE).unwrap();
        assert_eq!((img.channels, probe_gif(&opaque).unwrap().2), (3, 3));
        assert_eq!(img.data, WHITE.repeat(4));
    }

    #[test]
    fn interlaced_rows_land_in_pass_order() {
        // Ten rows of one pixel, stored as rows 0 8 / 4 / 2 6 / 1 3 5 7 9;
        // row y holds index y mod 4.
        let file = gif(
            (1, 10),
            &[Frame {
                indices: [0, 8, 4, 2, 6, 1, 3, 5, 7, 9].map(|y| y % 4).to_vec(),
                interlaced: true,
                ..frame((0, 0, 1, 10), 0, 0)
            }],
        );
        let img = decode_gif_capped(&file, Cap::NONE).unwrap();
        let want: Vec<u8> = (0..10).flat_map(|y| TABLE[y % 4]).collect();
        assert_eq!(img.data, want);
    }

    #[test]
    fn a_stream_past_4096_entries_keeps_12_bit_codes() {
        let indices: Vec<u8> = (0..6000u32).map(|i| (i % 7 % 4) as u8).collect();
        assert_eq!(lzw_decode(&lzw(&indices, 2), 2, 6000).unwrap(), indices);
    }

    #[test]
    fn lzw_kwkwk_and_growth() {
        // 0000 at min code size 2: clear, 0, code-for-00 (the KwKwK case on
        // the decoder side), 0, EOI — packed LSB-first below by hand is the
        // integration builder's job; here the decoder is fed the codes
        // 0,0,0,0 through a tiny local packer and must return them.
        fn pack(codes: &[(u32, u32)]) -> Vec<u8> {
            let mut out = Vec::new();
            let mut acc = 0u32;
            let mut bits = 0u32;
            for &(code, size) in codes {
                acc |= code << bits;
                bits += size;
                while bits >= 8 {
                    out.push((acc & 0xFF) as u8);
                    acc >>= 8;
                    bits -= 8;
                }
            }
            if bits > 0 {
                out.push(acc as u8);
            }
            out
        }
        // min 2: clear=4, eoi=5. Codes: clear(3b), 0, 0, 6(KwKwK: prev "0"
        // + first "0" = "00"; total so far 0,0,00 = 4 pixels), eoi.
        let data = pack(&[(4, 3), (0, 3), (0, 3), (6, 3), (5, 3)]);
        assert_eq!(lzw_decode(&data, 2, 4).unwrap(), vec![0, 0, 0, 0]);
    }
}
