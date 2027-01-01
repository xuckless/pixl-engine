//! The one call that touches no bytes: from what `probe` learned about a
//! source, the `Encode` that reproduces its own encoding most closely.
//!
//! PIXL makes no decisions inside a conversion. Matching a source's encoding
//! *is* a decision, so it lives here, outside one — pure, advisory, and
//! producing an ordinary `Encode` the caller can print, change or ignore.

use crate::error::PixlError;
use crate::request::{Encode, InputFormat, PngCompression, PngFilter, SourceInfo};
use crate::source_info::HeifCodec;

const OPERATION: &str = "suggest_encode";

/// What `encode` would reproduce this source's own encoding most closely.
///
/// PIXL makes no decisions inside a conversion. This is a decision, so it lives
/// outside one: it is pure, it reads nothing from disk, `convert` never calls it,
/// and its result is an ordinary `Encode` the caller can print, change or ignore
/// before putting it in a request. `threads` is the caller's thread count for
/// the encoders that take one; it does not affect the pixels.
///
/// Its one rule: every parameter that affects the pixels is matched; on the ones
/// that do not (PNG compression level and filter, JXL effort, JPEG Huffman
/// optimisation, AVIF speed, WebP method) the setting that gives the smallest
/// output is chosen; and no parameter the file does not state is ever invented —
/// the answer is then [`PixlError::Unsupported`] naming the field the caller
/// has to set and why the file cannot say.
///
/// What each format can and cannot state:
///
/// - **PNG** and **TIFF** are lossless: `Png { Best, Adaptive }` and
///   `Tiff { compression }` with the source's own scheme. A palette PNG is
///   written as truecolour, which is still the same pixels.
/// - **JPEG** is matched when its quantisation tables are the Annex K tables
///   scaled for some quality — every libjpeg-family encoder's output, including
///   PIXL's — giving `Jpeg { quality, subsampling, optimize: true }`. Custom
///   tables (Photoshop, mozjpeg's tuned ones) cannot be written by `turbojpeg`
///   1.4, so `encode.quality` is the caller's. A progressive source gets a
///   baseline suggestion: `Encode::Jpeg` has no progressive knob, and the scan
///   structure does not affect the pixels. A JPEG (or HEIF) carrying a gain
///   map is refused by `encode.gain_map` rather than suggested without its
///   HDR rendition: the map's numbers are not in probe's record.
/// - **WebP** is matched when lossless (`WebP { quality: 100, lossless: true,
///   method: 6 }`); a lossy WebP does not record its quality.
/// - **JPEG XL** is matched when the file says it is lossless
///   (`JxlLossless { effort: 9, threads }`); a lossy JXL does not record its
///   distance. A JXL carrying JPEG reconstruction data is still matched by
///   `JxlLossless` — the pixels are reproduced exactly; `JpegFromJxl` is the way
///   back to the JPEG, not a same-format encode.
/// - **HEIC and AVIF** never record the quality they were encoded at, so they
///   are always refused — but the refusal states everything the file *does*
///   say (codec, chroma, bit depth) as the `Encode` literal with only `quality`
///   left to fill in. HEIC is read but not written, so a HEIC's literal is the
///   `Encode::Avif` one, and the refusal says so.
/// - **RAW** has no same-format encoder; nothing outputs RAW. `Encode::Dng` is
///   the lossless container for a mosaic.
/// - **PSD and GIF** are read but never written, so both refuse naming the
///   closest lossless container (`Encode::Tiff` for a PSD's composited
///   pixels, `Encode::Png` for a GIF's final frame).
///
/// `threads == 0` is an `InvalidRequest` on `threads`; a `SourceInfo` whose
/// record for its own `input` is `None` (hand-built — `probe` always fills it)
/// is an `InvalidRequest` on `source.<format>`.
pub fn suggest_encode(source: SourceInfo, threads: u32) -> Result<Encode, PixlError> {
    if threads == 0 {
        return Err(PixlError::invalid(
            "threads",
            "must be at least 1; it is the thread count handed to the encoders that take one",
        ));
    }
    if threads > 1024 {
        return Err(PixlError::invalid(
            "threads",
            format!("must be at most 1024 (the engine's thread bound), got {threads}"),
        ));
    }
    if source.input == InputFormat::MasterCache {
        return Err(PixlError::unsupported(
            OPERATION,
            "a master cache is PIXL's working file, not a picture to re-encode: Encode::MasterCache makes one from the original, and a render from it names its own encoding",
        ));
    }
    if source.is_raw_mosaic || source.input == InputFormat::Raw {
        return Err(PixlError::unsupported(
            OPERATION,
            "a RAW source has no same-format encoder: nothing outputs RAW. Encode::Dng is the lossless container for a sensor mosaic; any pixel format needs request.raw set as well",
        ));
    }

    match source.input {
        InputFormat::Jpeg => {
            let jpeg = source.jpeg.ok_or_else(|| missing("source.jpeg"))?;
            // A gain map is a parameter the file states but probe's record
            // cannot rebuild an encode from (it needs the map's numbers
            // and its SDR rendition): suggesting `gain_map: None` would
            // silently shed the HDR rendition the caller asked to match.
            if source.gain_map.is_some() {
                return Err(PixlError::unsupported(
                    OPERATION,
                    "this JPEG carries a gain map, an HDR rendition Encode::Jpeg can write (encode.gain_map) but whose numbers no suggestion can reconstruct from what probe reads — state the GainMapEncode yourself in encode.gain_map",
                ));
            }
            let Some(subsampling) = jpeg.subsampling else {
                return Err(PixlError::unsupported(
                    OPERATION,
                    "this JPEG uses 4:4:0, 4:1:1 or 4:4:1 chroma subsampling, which Encode::Jpeg cannot write (it takes 4:4:4, 4:2:2, 4:2:0 or greyscale); pick encode.subsampling yourself",
                ));
            };
            match jpeg.quality {
                Some(quality) => Ok(Encode::Jpeg {
                    quality,
                    subsampling,
                    optimize: true,
                    gain_map: None,
                }),
                None => Err(PixlError::unsupported(
                    OPERATION,
                    format!(
                        "this JPEG's quantisation tables are not a scaling of the Annex K standard tables, so no libjpeg quality reproduces them, and turbojpeg 1.4 cannot write custom quant tables. Set encode.quality yourself in Encode::Jpeg {{ quality: <yours>, subsampling: Subsampling::{subsampling:?}, optimize: true, gain_map: None }}"
                    ),
                )),
            }
        }
        InputFormat::Png => {
            source.png.ok_or_else(|| missing("source.png"))?;
            Ok(Encode::Png {
                compression: PngCompression::Best,
                filter: PngFilter::Adaptive,
            })
        }
        InputFormat::Tiff => {
            let tiff = source.tiff.ok_or_else(|| missing("source.tiff"))?;
            let Some(compression) = tiff.compression else {
                return Err(PixlError::unsupported(
                    OPERATION,
                    format!(
                        "this TIFF uses {} (tag 259 = {}), which Encode::Tiff cannot write (it takes None, Lzw or Deflate); pick encode.compression yourself",
                        match tiff.compression_tag {
                            2 => "CCITT modified Huffman RLE",
                            3 => "CCITT Group 3 fax",
                            4 => "CCITT Group 4 fax",
                            6 => "old-style JPEG",
                            7 => "JPEG",
                            32773 => "PackBits",
                            34712 => "JPEG 2000",
                            50000 => "Zstd",
                            50001 => "WebP",
                            _ => "an unrecognised compression scheme",
                        },
                        tiff.compression_tag
                    ),
                ));
            };
            Ok(Encode::Tiff { compression })
        }
        InputFormat::WebP => {
            let webp = source.webp.ok_or_else(|| missing("source.webp"))?;
            if webp.animated {
                return Err(PixlError::unsupported(
                    OPERATION,
                    "this WebP is an animation; this call reads one picture and will not pick a frame, so there is no encode to suggest",
                ));
            }
            if webp.lossless {
                Ok(Encode::WebP {
                    quality: 100,
                    lossless: true,
                    method: 6,
                })
            } else {
                Err(PixlError::unsupported(
                    OPERATION,
                    "a lossy WebP does not record the quality it was encoded at. Set encode.quality yourself in Encode::WebP { quality: <yours>, lossless: false, method: 6 }",
                ))
            }
        }
        InputFormat::Jxl => {
            let jxl = source.jxl.ok_or_else(|| missing("source.jxl"))?;
            if jxl.lossless == Some(true) {
                Ok(Encode::JxlLossless { effort: 9, threads })
            } else {
                Err(PixlError::unsupported(
                    OPERATION,
                    "this JXL does not say it is lossless (uses_original_profile is clear, which a VarDCT encode leaves so), and a lossy JXL does not record its butteraugli distance. Set encode.distance yourself in Encode::JxlLossy { distance: <yours>, effort: 9, threads }",
                ))
            }
        }
        InputFormat::Heif => {
            let Some(heif) = source.heif else {
                return Err(PixlError::unsupported(
                    OPERATION,
                    "this HEIF's primary item is neither HEVC (hvcC) nor AV1 (av1C), so there is no same-format encode (PIXL's one HEIF encoder writes AV1)",
                ));
            };
            let Some(chroma) = heif.chroma else {
                return Err(PixlError::unsupported(
                    OPERATION,
                    format!(
                        "this {}-bit {} is monochrome, which Encode::Avif does not write (it takes 4:2:0, 4:2:2 or 4:4:4); pick encode.chroma yourself",
                        heif.bit_depth,
                        match heif.codec {
                            HeifCodec::Hevc => "HEIC (HEVC)",
                            HeifCodec::Av1 => "AVIF (AV1)",
                        }
                    ),
                ));
            };
            // The matrix, where the file states one; otherwise the caller
            // names it too (a file with no `nclx` says nothing, whatever
            // readers assume).
            let matrix = match heif.matrix {
                Some(m) => format!("YCbCrMatrix::{m:?}"),
                None => "<yours: the file states none — set encode.matrix>".to_string(),
            };
            // HEIC is read but not written: both codecs name the AVIF literal.
            // The layout is the file's own; PIXL's grid has square tiles, so
            // any other is the caller's to restate.
            let tiling = match heif.grid {
                None => "AvifTiling::Single".to_string(),
                Some(g) if g.tile_width == g.tile_height => {
                    format!("AvifTiling::Grid {{ tile: {} }}", g.tile_width)
                }
                Some(g) => format!(
                    "<yours: the file is a grid of {}x{} tiles, and AvifTiling::Grid's are square>",
                    g.tile_width, g.tile_height
                ),
            };
            let gain_map = if source.gain_map.is_some() {
                "<yours: the file carries a gain map — set encode.gain_map>"
            } else {
                "None"
            };
            let literal = format!(
                "Encode::Avif {{ quality: <yours>, lossless: false, bit_depth: {}, chroma: Chroma::{chroma:?}, speed: 0, matrix: {matrix}, gain_map: {gain_map}, threads: {}, tune: <yours: the file does not record its tuning>, tiling: {tiling} }}",
                heif.bit_depth,
                threads.clamp(1, 64)
            );
            let not_written = match heif.codec {
                HeifCodec::Hevc => {
                    ". PIXL does not write HEIC, so the closest same-container encode is AVIF"
                }
                HeifCodec::Av1 => "",
            };
            Err(PixlError::unsupported(
                OPERATION,
                format!(
                    "{} does not record the quality it was encoded at; the file states {}-bit {:?} chroma. Set encode.quality yourself: {literal}{not_written}",
                    match heif.codec {
                        HeifCodec::Hevc => "HEIC (HEVC)",
                        HeifCodec::Av1 => "AVIF (AV1)",
                    },
                    heif.bit_depth,
                    chroma,
                ),
            ))
        }
        InputFormat::Psd => Err(PixlError::unsupported(
            OPERATION,
            "PIXL does not write PSD, so there is no same-format encode to suggest: the closest lossless container Encode::Tiff { compression: TiffCompression::Deflate } reproduces the composited pixels — state encode.compression yourself if another TIFF scheme is wanted",
        )),
        InputFormat::Gif => Err(PixlError::unsupported(
            OPERATION,
            "PIXL does not write GIF, so there is no same-format encode to suggest: the closest lossless container Encode::Png { compression: PngCompression::Best, filter: PngFilter::Adaptive } reproduces the final composited frame — state encode.compression and encode.filter yourself if another PNG setting is wanted",
        )),
        // Handled above; kept explicit so a new InputFormat cannot fall through.
        InputFormat::Raw => Err(PixlError::unsupported(
            OPERATION,
            "a RAW source has no same-format encoder",
        )),
        InputFormat::MasterCache => Err(PixlError::unsupported(
            OPERATION,
            "a master cache is PIXL's working file, not a picture to re-encode",
        )),
    }
}

fn missing(field: &str) -> PixlError {
    PixlError::invalid(
        field,
        "this SourceInfo carries no record for its own format; probe() always fills it, so this one was built by hand",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::ColourSource;
    use crate::request::{Chroma, Depth, Subsampling, TiffCompression};
    use crate::source_info::*;

    fn info(input: InputFormat) -> SourceInfo {
        SourceInfo {
            format: input.name().to_string(),
            input,
            width: 8,
            height: 8,
            channels: 3,
            depth: Depth::Eight,
            bits: 8,
            bytes: 0,
            has_exif: false,
            has_icc: false,
            has_xmp: false,
            has_cicp: false,
            has_iptc: false,
            colour: String::new(),
            colour_source: ColourSource::Assumed,
            transfer: crate::color::SignalTransfer::Sdr,
            peak_nits: None,
            orientation: None,
            exif_orientation: None,
            is_raw_mosaic: false,
            raw_cfa: None,
            jpeg: None,
            heif: None,
            png: None,
            webp: None,
            jxl: None,
            tiff: None,
            dng: None,
            as_shot_white: None,
            camera_profile: None,
            camera_colour: None,
            gain_map: None,
            lens: None,
            master_cache: None,
            raw_previews: Vec::new(),
        }
    }

    fn jpeg(quality: Option<u8>) -> SourceInfo {
        let mut s = info(InputFormat::Jpeg);
        s.jpeg = Some(JpegInfo {
            quality,
            luma_quant_table: vec![1; 64],
            chroma_quant_table: None,
            subsampling: Some(Subsampling::Yuv422),
            progressive: true,
            optimized_huffman: true,
            restart_interval: 0,
            components: 3,
        });
        s
    }

    #[test]
    fn a_zero_thread_count_is_refused_before_the_format_is_looked_at() {
        let err = suggest_encode(jpeg(Some(90)), 0).unwrap_err();
        assert!(matches!(err, PixlError::InvalidRequest { field, .. } if field == "threads"));
        // Past the engine's thread bound, a JXL suggestion would hand the
        // count straight to libjxl's runner creation.
        let err = suggest_encode(jpeg(Some(90)), u32::MAX).unwrap_err();
        assert!(matches!(err, PixlError::InvalidRequest { field, .. } if field == "threads"));
    }

    #[test]
    fn a_gain_map_is_refused_by_name_not_silently_dropped() {
        use crate::gainmap::{GainMapInfo, GainMapKind};
        let mut s = jpeg(Some(90));
        s.gain_map = Some(GainMapInfo {
            kind: GainMapKind::UltraHdrXmp,
            width: 8,
            height: 8,
            channels: 1,
            base_headroom_stops: Some(0.0),
            alternate_headroom_stops: Some(3.0),
        });
        let err = suggest_encode(s, 1).unwrap_err();
        assert!(err.to_string().contains("encode.gain_map"), "{err}");
    }

    #[test]
    fn a_hand_built_source_info_without_its_own_record_is_refused_by_field_name() {
        let err = suggest_encode(info(InputFormat::Jpeg), 1).unwrap_err();
        assert!(matches!(err, PixlError::InvalidRequest { field, .. } if field == "source.jpeg"));
        let err = suggest_encode(info(InputFormat::Tiff), 1).unwrap_err();
        assert!(matches!(err, PixlError::InvalidRequest { field, .. } if field == "source.tiff"));
    }

    #[test]
    fn a_progressive_jpeg_with_a_known_quality_gets_a_baseline_encode_at_that_quality() {
        assert_eq!(
            suggest_encode(jpeg(Some(90)), 1).unwrap(),
            Encode::Jpeg {
                quality: 90,
                subsampling: Subsampling::Yuv422,
                optimize: true,
                gain_map: None,
            }
        );
    }

    #[test]
    fn a_jpeg_without_a_quality_names_the_field_and_the_reason() {
        let err = suggest_encode(jpeg(None), 1).unwrap_err();
        let PixlError::Unsupported { operation, detail } = err else {
            panic!("expected Unsupported, got {err:?}");
        };
        assert_eq!(operation, OPERATION);
        assert!(detail.contains("quant") && detail.contains("encode.quality"));
        assert!(detail.contains("Subsampling::Yuv422"));
    }

    #[test]
    fn an_avif_refusal_states_the_depth_and_chroma_it_read() {
        let mut s = info(InputFormat::Heif);
        s.heif = Some(HeifInfo {
            codec: HeifCodec::Av1,
            chroma: Some(Chroma::Yuv444),
            bit_depth: 12,
            matrix: Some(crate::request::YCbCrMatrix::Bt709),
            grid: None,
            chroma_siting: None,
        });
        let err = suggest_encode(s.clone(), 1).unwrap_err();
        let PixlError::Unsupported { detail, .. } = err else {
            panic!("expected Unsupported, got {err:?}");
        };
        assert!(detail.contains("Encode::Avif"));
        assert!(detail.contains("bit_depth: 12"));
        assert!(detail.contains("Chroma::Yuv444"));
        assert!(detail.contains("speed: 0"));
        assert!(detail.contains("matrix: YCbCrMatrix::Bt709"));
        // A file with no nclx states no matrix: the caller names it.
        if let Some(h) = s.heif.as_mut() {
            h.matrix = None;
        }
        let err = suggest_encode(s, 1).unwrap_err();
        let PixlError::Unsupported { detail, .. } = err else {
            panic!("expected Unsupported, got {err:?}");
        };
        assert!(detail.contains("encode.matrix"));
    }

    #[test]
    fn the_lossless_formats_are_matched_at_their_smallest_setting() {
        let mut s = info(InputFormat::Png);
        s.png = Some(PngInfo {
            bit_depth: 8,
            color_type: "Indexed".into(),
            interlaced: true,
            has_palette: true,
        });
        assert_eq!(
            suggest_encode(s, 1).unwrap(),
            Encode::Png {
                compression: PngCompression::Best,
                filter: PngFilter::Adaptive
            }
        );

        let mut s = info(InputFormat::Tiff);
        s.tiff = Some(TiffInfo {
            compression: Some(TiffCompression::Deflate),
            compression_tag: 8,
            predictor: 2,
            planar: true,
        });
        assert_eq!(
            suggest_encode(s, 1).unwrap(),
            Encode::Tiff {
                compression: TiffCompression::Deflate
            }
        );

        let mut s = info(InputFormat::Jxl);
        s.jxl = Some(JxlInfo {
            has_jpeg_reconstruction: false,
            uses_original_profile: true,
            lossless: Some(true),
        });
        assert_eq!(
            suggest_encode(s, 7).unwrap(),
            Encode::JxlLossless {
                effort: 9,
                threads: 7
            }
        );
    }

    #[test]
    fn an_animated_webp_is_refused_even_when_lossless() {
        let mut s = info(InputFormat::WebP);
        s.webp = Some(WebpInfo {
            lossless: true,
            has_alpha: false,
            animated: true,
        });
        let err = suggest_encode(s, 1).unwrap_err();
        assert!(
            matches!(err, PixlError::Unsupported { ref detail, .. } if detail.contains("animation"))
        );
    }
}
