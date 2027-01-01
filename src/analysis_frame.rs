//! The frame an analysis reads — `segment`, the prompt encoder, `faces`,
//! `suggest_upright`, `suggest_lateral_ca`, `suggest_heal_source` — as one
//! value: linear PixlRGB `f32` (one or three channels), oriented and
//! through the lens, with what is known of the planes behind it.
//!
//! It comes from a file ([`read_file`]: decoded, turned, moved into the
//! working space and lens-corrected as `convert` does each, the file's own
//! encoding kept for a model shown the source as it is) or from a graph
//! image ([`LinearFrame::of_image`], already all of that). Each analysis
//! starts from it; none reads a file of its own any more.

use crate::color::{ColourSpaceRef, RenderingIntent, cms};
use crate::error::PixlError;
use crate::metadata::ImagePlanes;

/// An analysis's frame.
pub(crate) struct LinearFrame {
    /// Interleaved linear PixlRGB, `width × height × channels`.
    pub samples: Vec<f32>,
    /// 1 or 3.
    pub channels: u8,
    pub width: u32,
    pub height: u32,
    /// A developed RAW's camera planes, mapped to PixlRGB.
    pub planes: ImagePlanes,
    /// The frame's own primaries into the working space (`working = M ·
    /// frame`): the file's, carried on the graph image; `None` for a grey
    /// frame.
    pub primaries: Option<[[f32; 3]; 3]>,
    /// A lens correction changed the pixels on the way in.
    pub lens_applied: bool,
    pub decode_ms: u64,
}

impl LinearFrame {
    /// A graph image as the frame `what` reads: whole (its frame at the
    /// canvas origin) and SDR (no headroom; refused otherwise, as a file
    /// with an HDR transfer is).
    pub(crate) fn of_image(
        img: &crate::graph::ImageValue,
        what: &str,
    ) -> Result<LinearFrame, PixlError> {
        if (img.rect.x, img.rect.y) != (0, 0) {
            return Err(PixlError::invalid(
                "inputs",
                format!("{what} reads a whole frame at the canvas origin — Place it first"),
            ));
        }
        if let Some(nits) = img.colour.headroom_nits {
            return Err(PixlError::unsupported(
                &format!("{what} of an hdr image"),
                format!(
                    "the image reaches {nits} cd/m²; {what} reads display-referred pixels — tone map it to SDR first"
                ),
            ));
        }
        Ok(LinearFrame {
            samples: img.rgb.cpu()?.to_vec(),
            channels: img.channels,
            width: img.rect.width,
            height: img.rect.height,
            planes: img.planes,
            // The image's own frame primaries (a decoded file's, not the
            // working space's): what a measurement in `ChannelPlanes::Frame`
            // reads (pitfall 32).
            primaries: (img.channels == 3).then_some(img.primaries),
            lens_applied: false,
            decode_ms: 0,
        })
    }

    /// The frame as a display shows it: sRGB-encoded (grey: its light
    /// through the sRGB curve), not clamped.
    pub(crate) fn srgb(&self, threads: usize) -> Result<Vec<f32>, PixlError> {
        let to = match self.channels {
            1 => cms::grey_profile_for(&ColourSpaceRef::Srgb)?,
            _ => cms::profile_for(&ColourSpaceRef::Srgb)?,
        };
        cms::linear_f32_to_space(
            &self.samples,
            self.channels,
            &to,
            RenderingIntent::RelativeColorimetric,
            true,
            threads,
        )
    }
}
