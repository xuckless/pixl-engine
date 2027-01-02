//! Image XObjects and inline images as `Image`s for `Resources::stills`: DCT
//! through the engine's JPEG decoder (in the colour space the file states),
//! JPEG 2000, fax, JBIG2 and raw samples (Flate, LZW, RunLength, …) in every
//! colour space the converter takes; an `/SMask`, a stencil `/Mask` or a
//! colour key as alpha; an `/ImageMask` as a stencil.

use std::rc::Rc;

use super::colour::{self, Converter, Cs, Fail};
use crate::color::{ColourSpaceRef, cms};
use crate::error::PixlError;
use crate::graph::lower::layered_files::no_meta;
use crate::image::Image;
use crate::limits::{Cap, Limits};
use crate::pdf::ccitt::{self, FaxParams, Scheme};
use crate::pdf::jpx::{self, JpxColour};
use crate::pdf::{Dict, Object, PdfFile, Stream, jbig2};
use crate::request::{Depth, InputFormat};

/// What an image XObject made.
pub(super) enum Picture {
    /// A tagged picture (alpha from its `/SMask` when it has one).
    Colour(Image),
    /// A stencil: 1 channel, 255 where the current fill colour paints.
    Stencil(Image),
}

fn tag(image: &mut Image, space: &ColourSpaceRef) -> Result<(), PixlError> {
    image.meta.icc = Some(cms::icc_bytes(&cms::profile_for(space)?)?);
    Ok(())
}

/// Unpack `bpc`-bit samples of `rows × stride` into `u16`s scaled to `0..=65535`.
fn unpack(data: &[u8], w: usize, h: usize, n: usize, bpc: usize) -> Vec<u16> {
    let stride = (w * n * bpc).div_ceil(8);
    let max = (1u32 << bpc) - 1;
    let mut out = Vec::with_capacity(w * h * n);
    for y in 0..h {
        let row = &data[y * stride..(y + 1) * stride];
        for i in 0..w * n {
            let v = match bpc {
                8 => u32::from(row[i]),
                16 => u32::from(row[2 * i]) << 8 | u32::from(row[2 * i + 1]),
                _ => {
                    let bit = i * bpc;
                    u32::from(row[bit / 8] >> (8 - bpc - bit % 8)) & max
                }
            };
            out.push((v * 65535 / max) as u16);
        }
    }
    out
}

/// DeviceGray and CalGray are read on the sRGB curve, as a paint of them is.
fn gray_space() -> Result<ColourSpaceRef, PixlError> {
    let profile = cms::grey_profile_for(&ColourSpaceRef::Srgb)?;
    Ok(ColourSpaceRef::Icc(cms::icc_bytes(&profile)?))
}

fn pack(
    samples: &[u16],
    channels: u8,
    w: u32,
    h: u32,
    depth: Depth,
    space: &ColourSpaceRef,
) -> Result<Image, PixlError> {
    let want = w as usize * h as usize * usize::from(channels);
    if samples.len() != want {
        return Err(PixlError::invariant(
            "pdf image",
            format!("{} samples for an image of {want}", samples.len()),
        ));
    }
    let data: Vec<u8> = match depth {
        Depth::Eight => samples
            .iter()
            .map(|v| ((u32::from(*v) * 255 + 32767) / 65535) as u8)
            .collect(),
        Depth::Sixteen | Depth::F32 => samples.iter().flat_map(|v| v.to_ne_bytes()).collect(),
    };
    let mut image = Image {
        width: w,
        height: h,
        channels,
        depth,
        data,
        meta: no_meta(),
    };
    tag(&mut image, space)?;
    Ok(image)
}

/// The image `s` (an XObject, or an inline one with its short keys).
/// `Ok(Err(reason))` is an image that is listed in `skipped`, `Err` a refusal.
pub(super) fn load(
    file: &mut PdfFile,
    s: &Stream,
    resources: &Dict,
    conv: &Converter,
    limits: Option<&Limits>,
    ahead: Option<Result<Image, PixlError>>,
) -> Result<Result<Picture, String>, PixlError> {
    // A soft mask, else a stencil that says where the picture shows.
    let mut mask = None;
    for key in ["SMask", "Mask"] {
        let Some(Object::Stream(m)) = file.get_key(&s.dict, key)? else {
            continue;
        };
        let image = match picture(file, &m, resources, conv, limits, None, None)? {
            Ok(Picture::Colour(i) | Picture::Stencil(i)) if i.channels == 1 => i,
            Ok(_) => {
                return Ok(Err(format!(
                    "an image whose /{key} is not a one-channel image"
                )));
            }
            Err(why) => return Ok(Err(format!("an image whose /{key} is {why}"))),
        };
        let matte = match file.get_key(&m.dict, "Matte")? {
            Some(o) => file.numbers(&o)?,
            None => Vec::new(),
        };
        mask = Some(Mask { image, matte });
        break;
    }
    let image = match picture(file, s, resources, conv, limits, mask.as_ref(), ahead)? {
        Ok(Picture::Colour(image)) => image,
        other => return Ok(other),
    };
    Ok(Ok(Picture::Colour(match mask {
        Some(Mask { image: mask, .. }) if !image.has_alpha() => {
            let size = (image.width.max(mask.width), image.height.max(mask.height));
            Cap::new(limits, "limits").check(size.0.into(), size.1.into())?;
            with_alpha(&image, &mask, size)
        }
        Some(_) | None => image,
    })))
}

/// An image's mask: one channel.
struct Mask {
    image: Image,
    /// The colour, in the image's own space, that its samples are already
    /// blended with by the mask; empty when they are not.
    matte: Vec<f64>,
}

impl Mask {
    /// Undo that blend (§11.6.5.3): `c = m + (c′ − m) / α`, held to what the
    /// samples can state. `ranges` is what 0 and 65535 stand for.
    fn unmatte(
        &self,
        samples: &mut [u16],
        ranges: &[[f64; 2]],
        size: (u32, u32),
    ) -> Result<(), String> {
        if self.matte.is_empty() {
            return Ok(());
        }
        if self.matte.len() != ranges.len() || (self.image.width, self.image.height) != size {
            return Err("an image whose mask's /Matte does not fit it".into());
        }
        for (i, px) in samples.chunks_exact_mut(ranges.len()).enumerate() {
            let alpha = f64::from(grey(&self.image, i)) / 65535.0;
            if alpha == 0.0 {
                continue;
            }
            for ((v, m), [low, high]) in px.iter_mut().zip(&self.matte).zip(ranges) {
                let m = (m - low) / (high - low);
                let c = m + (f64::from(*v) / 65535.0 - m) / alpha;
                *v = (c.clamp(0.0, 1.0) * 65535.0).round() as u16;
            }
        }
        Ok(())
    }
}

/// Sample `i` of a one-channel image, over `0..=65535`.
fn grey(image: &Image, i: usize) -> u16 {
    match image.depth {
        Depth::Eight => u16::from(image.data[i]) * 257,
        Depth::Sixteen | Depth::F32 => {
            u16::from_ne_bytes([image.data[2 * i], image.data[2 * i + 1]])
        }
    }
}

/// `image` with `mask` as its alpha, at `size`: the larger of the two, so that
/// neither loses a sample (the other's stand for several).
fn with_alpha(image: &Image, mask: &Image, size: (u32, u32)) -> Image {
    let bytes = image.depth.bytes();
    let step = usize::from(image.channels) * bytes;
    let at = |of: &Image, x: u32, y: u32| {
        let on =
            |v: u32, from: u32, to: u32| (u64::from(v) * u64::from(from) / u64::from(to)) as usize;
        on(y, of.height, size.1) * of.width as usize + on(x, of.width, size.0)
    };
    let mut data = Vec::with_capacity(size.0 as usize * size.1 as usize * (step + bytes));
    for y in 0..size.1 {
        for x in 0..size.0 {
            let from = at(image, x, y) * step;
            data.extend_from_slice(&image.data[from..from + step]);
            let v = grey(mask, at(mask, x, y));
            match image.depth {
                Depth::Eight => data.push((v / 257) as u8),
                Depth::Sixteen | Depth::F32 => data.extend_from_slice(&v.to_ne_bytes()),
            }
        }
    }
    Image {
        width: size.0,
        height: size.1,
        channels: image.channels + 1,
        depth: image.depth,
        data,
        meta: image.meta.clone(),
    }
}

/// A bilevel page (1 where black) as samples, 0 or 65535.
fn bilevel(px: &[u8], black_is_one: bool) -> Vec<u16> {
    px.iter()
        .map(|v| if (*v == 1) == black_is_one { 65535 } else { 0 })
        .collect()
}

/// The picture of `s` by itself: `mask`'s matte undone, and a colour key as
/// alpha when it has no `mask`. `ahead` is its JPEG where that is decoded
/// already ([`jpeg_of`]).
fn picture(
    file: &mut PdfFile,
    s: &Stream,
    resources: &Dict,
    conv: &Converter,
    limits: Option<&Limits>,
    mask: Option<&Mask>,
    ahead: Option<Result<Image, PixlError>>,
) -> Result<Result<Picture, String>, PixlError> {
    let get = |f: &mut PdfFile, k: &str, short: &str| -> Result<Option<Object>, PixlError> {
        Ok(f.get_key(&s.dict, k)?.or(f.get_key(&s.dict, short)?))
    };
    let side = |f: &mut PdfFile, k: &str, short: &str| -> Result<Option<u32>, PixlError> {
        Ok(get(f, k, short)?
            .and_then(|o| o.int())
            .and_then(|v| u32::try_from(v).ok())
            .filter(|v| *v > 0))
    };
    let (Some(mut w), Some(mut h)) = (side(file, "Width", "W")?, side(file, "Height", "H")?) else {
        return Ok(Err("an image with no usable Width/Height".into()));
    };
    let cap = || Cap::new(limits, "limits");
    cap().check(u64::from(w), u64::from(h))?;
    let (mut wu, mut hu) = (w as usize, h as usize);
    let stencil = get(file, "ImageMask", "IM")?.is_some_and(|o| o == Object::Bool(true));
    let mut bits = if stencil {
        1
    } else {
        get(file, "BitsPerComponent", "BPC")?
            .and_then(|o| o.int())
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or(8)
    };
    let decode = match get(file, "Decode", "D")? {
        Some(o) => file.numbers(&o)?,
        None => Vec::new(),
    };
    let key: Option<Vec<f64>> = match file.get_key(&s.dict, "Mask")? {
        Some(o @ Object::Array(_)) if mask.is_none() => Some(file.numbers(&o)?),
        _ => None,
    };
    let decoded = file.decode_stream(s)?;
    let filter = decoded.stopped_at.as_ref().map(|f| f.filter.as_str());
    let none = Dict::default();
    let params = decoded.stopped_at.as_ref().map_or(&none, |f| &f.params);
    let data = &decoded.data;
    let space = match get(file, "ColorSpace", "CS")? {
        Some(o) if !stencil => {
            let spaces = match file.get_key(resources, "ColorSpace")? {
                Some(Object::Dict(d)) => d,
                _ => Dict::default(),
            };
            Some(colour::parse(file, &o, &spaces, 0)?)
        }
        _ => None,
    };
    if let Some(Cs::Unsupported(why)) = space.as_deref() {
        return Ok(Err(format!("an image in {why}")));
    }
    let stated = space.as_ref().map_or(1, |cs| cs.components());
    let mut alpha: Option<Vec<u16>> = None;
    let mut own_space: Option<Cs> = None;
    let mut samples: Vec<u16> = match filter {
        None => {
            if ![1, 2, 4, 8, 16].contains(&bits) {
                return Ok(Err(format!("an image of {bits} bits per component")));
            }
            let stride = (wu * stated * bits).div_ceil(8);
            if data.len() < stride * hu {
                return Ok(Err("an image whose data is shorter than its size".into()));
            }
            unpack(data, wu, hu, stated, bits)
        }
        // The JPEG's samples; the stated space, `/Decode` and masks read them as
        // any other's, and only an image with no space takes its profile.
        Some("DCTDecode") if !stencil => {
            let jpeg = match ahead.unwrap_or_else(|| jpeg_of(data, limits)) {
                Ok(i) => i,
                Err(e @ PixlError::TooLarge { .. }) => return Err(e),
                Err(e) => return Ok(Err(format!("a JPEG the engine's decoder refuses ({e})"))),
            };
            (w, h) = (jpeg.width, jpeg.height);
            (wu, hu) = (w as usize, h as usize);
            let channels = usize::from(jpeg.channels);
            if space.as_ref().is_some_and(|cs| cs.components() != channels) {
                return Ok(Err(
                    "a DCT image of other channels than its colour space's".into()
                ));
            }
            if space.is_none() {
                own_space = Some(match jpeg.meta.icc {
                    Some(profile) => colour::icc_space(channels, profile),
                    None if channels == 1 => Cs::Gray,
                    None => Cs::Rgb,
                });
            }
            bits = 8;
            jpeg.data.iter().map(|v| u16::from(*v) * 257).collect()
        }
        // One channel of bits, whatever the dictionary claims.
        Some(f @ ("CCITTFaxDecode" | "JBIG2Decode")) if stated != 1 => {
            return Ok(Err(format!(
                "an image with the {f} filter in a space of {stated} components"
            )));
        }
        Some("CCITTFaxDecode") => {
            let mut int = |k: &str, or: i64| -> Result<i64, PixlError> {
                Ok(file.get_key(params, k)?.and_then(|o| o.int()).unwrap_or(or))
            };
            let (k, columns) = (int("K", 0)?, int("Columns", 1728)?);
            let on = |k: &str| params.get(k) == Some(&Object::Bool(true));
            if columns != i64::from(w) {
                return Ok(Err("a fax image as wide as another".into()));
            }
            let fax = FaxParams {
                scheme: match k {
                    0 => Scheme::Group3,
                    1.. => Scheme::Group3Mixed,
                    _ => Scheme::Group4,
                },
                columns: wu,
                rows: hu,
                byte_align: on("EncodedByteAlign"),
            };
            bits = 1;
            bilevel(&ccitt::decode(data, &fax).0, on("BlackIs1"))
        }
        Some("JBIG2Decode") => {
            let globals = match file.get_key(params, "JBIG2Globals")? {
                Some(Object::Stream(g)) => file.stream_bytes(&g)?,
                _ => Vec::new(),
            };
            bits = 1;
            match jbig2::decode(&globals, data, wu, hu) {
                Ok(px) => bilevel(&px, false),
                Err(why) => return Ok(Err(why)),
            }
        }
        Some("JPXDecode") => {
            let within = |w: u64, h: u64| cap().check(w, h).is_ok();
            let jpx = match jpx::decode(data, &within) {
                Ok(j) => j,
                Err(why) => return Ok(Err(why)),
            };
            if (jpx.width, jpx.height) != (wu, hu) {
                return Ok(Err("a JPEG 2000 image of another size than stated".into()));
            }
            bits = jpx.bits as usize;
            let colours = jpx.channels - usize::from(jpx.alpha);
            if space.is_none() && !stencil {
                own_space = Some(match (&jpx.colour, colours) {
                    (JpxColour::Icc(p), n) => colour::icc_space(n, p.clone()),
                    (JpxColour::Cmyk, 4) => Cs::Cmyk,
                    (_, 1) => Cs::Gray,
                    (_, 3) => Cs::Rgb,
                    (_, n) => {
                        return Ok(Err(format!("a JPEG 2000 image of {n} channels")));
                    }
                });
            }
            let n = own_space.as_ref().map_or(stated, Cs::components);
            if colours < n {
                return Ok(Err("a JPEG 2000 image with too few channels".into()));
            }
            // Its own opacity counts only when the file says so.
            if jpx.alpha && file.get_key(&s.dict, "SMaskInData")?.and_then(|o| o.int()) == Some(1) {
                let of = jpx.samples.chunks_exact(jpx.channels);
                alpha = Some(of.map(|px| px[jpx.channels - 1]).collect());
            }
            jpx.samples
                .chunks_exact(jpx.channels)
                .flat_map(|px| px[..n].iter().copied())
                .collect()
        }
        Some(other) => return Ok(Err(format!("an image with the {other} filter"))),
    };
    if stencil {
        let invert = decode.first().is_some_and(|d| *d >= 0.5);
        // Sample 0 paints (Decode [0 1]); 1 paints under [1 0].
        let cov: Vec<u16> = samples
            .iter()
            .map(|v| if (*v == 0) != invert { 65535 } else { 0 })
            .collect();
        let mut image = pack(&cov, 1, w, h, Depth::Eight, &ColourSpaceRef::LinearSrgb)?;
        image.meta.icc = Some(cms::icc_bytes(&cms::linear_working(true)?)?);
        return Ok(Ok(Picture::Stencil(image)));
    }
    let cs = match (space, own_space) {
        (Some(cs), _) => cs,
        (None, Some(cs)) => Rc::new(cs),
        (None, None) => return Ok(Err("an image with no ColorSpace".into())),
    };
    if let Cs::Unsupported(why) = &*cs {
        return Ok(Err(format!("an image in {why}")));
    }
    let n = cs.components();
    if n == 0 {
        return Ok(Err("an image in a colour space that has no colours".into()));
    }
    if let Some(key) = &key {
        alpha = Some(keyed(&samples, n, bits, key));
    }
    let ranges: Vec<[f64; 2]> = (0..n)
        .map(|i| match (decode.get(2 * i), decode.get(2 * i + 1)) {
            (Some(a), Some(b)) => [*a, *b],
            _ => cs.decode(i, bits),
        })
        .collect();
    if let Some(mask) = mask
        && let Err(why) = mask.unmatte(&mut samples, &ranges, (w, h))
    {
        return Ok(Err(why));
    }
    let plain = (0..n).all(|i| ranges[i] == cs.decode(i, bits));
    let inverted = ranges.iter().all(|r| *r == [1.0, 0.0]);
    let depth = if bits > 8 {
        Depth::Sixteen
    } else {
        Depth::Eight
    };
    let as_is = match &*cs {
        Cs::Gray => Some(gray_space()?),
        Cs::Rgb => Some(ColourSpaceRef::Srgb),
        Cs::Icc {
            n: 1 | 3, profile, ..
        } => Some(ColourSpaceRef::Icc(profile.to_vec())),
        Cs::Icc { .. }
        | Cs::Cmyk
        | Cs::Indexed { .. }
        | Cs::Lab { .. }
        | Cs::Tint { .. }
        | Cs::Pattern(_)
        | Cs::Unsupported(_) => None,
    };
    let image = match (as_is, &*cs) {
        (Some(space), _) if plain || inverted => {
            let samples = if inverted {
                samples.iter().map(|v| 65535 - v).collect()
            } else {
                samples
            };
            pack(&samples, n as u8, w, h, depth, &space)?
        }
        (_, Cs::Indexed { base, hival, table }) if matches!(**base, Cs::Gray | Cs::Rgb) => {
            let k = base.components();
            let [lo, hi] = ranges[0];
            let mut out = Vec::with_capacity(wu * hu * k);
            for v in &samples {
                let entry = (lo + f64::from(*v) / 65535.0 * (hi - lo)).round();
                let at = (entry.max(0.0) as usize).min(*hival) * k;
                out.extend(table[at..at + k].iter().map(|b| u16::from(*b) * 257));
            }
            let space = if k == 1 {
                gray_space()?
            } else {
                ColourSpaceRef::Srgb
            };
            pack(&out, k as u8, w, h, Depth::Eight, &space)?
        }
        _ => {
            // Every other space goes through the converter into linear PixlRGB,
            // stored 16-bit under the linear working profile.
            let comps: Vec<f64> = samples
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let r = ranges[i % n];
                    r[0] + f64::from(*v) / 65535.0 * (r[1] - r[0])
                })
                .collect();
            let lin = match conv.linear_many(&cs, &comps, wu * hu) {
                Ok(l) => l,
                Err(Fail::Skip(why)) => return Ok(Err(format!("an image in {why}"))),
                Err(Fail::Refuse(e)) => return Err(e),
            };
            let s16: Vec<u16> = lin
                .iter()
                .map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
                .collect();
            let mut image = pack(
                &s16,
                3,
                w,
                h,
                Depth::Sixteen,
                &ColourSpaceRef::LinearPixlRgb,
            )?;
            image.meta.icc = Some(cms::icc_bytes(&cms::linear_working(false)?)?);
            image
        }
    };
    Ok(Ok(Picture::Colour(match alpha {
        Some(a) => {
            let mask = pack(&a, 1, w, h, Depth::Sixteen, &ColourSpaceRef::GenericGray22)?;
            with_alpha(&image, &mask, (w, h))
        }
        None => image,
    })))
}

/// A DCT stream's samples, as the caller's limits admit them.
pub(super) fn jpeg_of(data: &[u8], limits: Option<&Limits>) -> Result<Image, PixlError> {
    let cap = Cap::new(limits, "limits");
    crate::decode::decode_capped(InputFormat::Jpeg, data, 1, cap)
}

/// Opaque but where every component lies in `key`'s ranges (stated in the
/// samples' own numbers).
fn keyed(samples: &[u16], n: usize, bits: usize, key: &[f64]) -> Vec<u16> {
    let top = ((1u64 << bits.min(16)) - 1) as f64;
    samples
        .chunks_exact(n)
        .map(|px| {
            let hidden = key.len() >= 2 * n
                && px.iter().zip(key.as_chunks::<2>().0).all(|(v, r)| {
                    let v = (f64::from(*v) / 65535.0 * top).round();
                    v >= r[0] && v <= r[1]
                });
            if hidden { 0 } else { 65535 }
        })
        .collect()
}
