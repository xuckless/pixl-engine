//! What a HEIF file says of its primary image's coded stream: the codec
//! record, the subsampling, the chroma siting and the range. Read from the
//! container alone, so it is the same on every platform, whichever decoder
//! makes the pixels.

use std::collections::HashSet;

use super::heif::{be16, be32, boxes, find_box, full_box};
use crate::source_info::{ChromaLocation, ChromaSiting};

/// A property list: `(box type, payload)` in association order.
pub(super) type Props<'a> = Vec<([u8; 4], &'a [u8])>;

// ── The container ─────────────────────────────────────────────────────────────

/// The boxes inside `meta`.
pub(super) fn meta_boxes(data: &[u8]) -> Option<Vec<([u8; 4], &[u8])>> {
    let top = boxes(data);
    let (_, _, meta) = full_box(find_box(&top, b"meta")?)?;
    Some(boxes(meta))
}

/// The primary item's ID (`pitm`).
pub(super) fn primary_item(meta: &[([u8; 4], &[u8])]) -> Option<u32> {
    let (version, _, pitm) = full_box(find_box(meta, b"pitm")?)?;
    if version == 0 {
        Some(be16(pitm, 0)? as u32)
    } else {
        be32(pitm, 0)
    }
}

/// The properties associated with `item`, in association order. An index
/// past the end of `ipco` is skipped.
pub(super) fn item_properties<'a>(meta: &[([u8; 4], &'a [u8])], item: u32) -> Option<Props<'a>> {
    let mut found = Vec::new();
    each_item(meta, |id, props| {
        let hit = id == item;
        if hit {
            found = props;
        }
        hit
    })?;
    Some(found)
}

/// Calls `of` with each `ipma` entry's item and properties, until it answers
/// `true` or the entries end. `None` for a container that cannot be walked.
fn each_item<'a>(
    meta: &[([u8; 4], &'a [u8])],
    mut of: impl FnMut(u32, Props<'a>) -> bool,
) -> Option<()> {
    let iprp = boxes(find_box(meta, b"iprp")?);
    let ipco = boxes(find_box(&iprp, b"ipco")?);
    let (version, flags, ipma) = full_box(find_box(&iprp, b"ipma")?)?;
    let entries = be32(ipma, 0)?;
    let mut at = 4usize;
    for _ in 0..entries {
        let id = if version < 1 {
            at += 2;
            be16(ipma, at - 2)? as u32
        } else {
            at += 4;
            be32(ipma, at - 4)?
        };
        let count = *ipma.get(at)? as usize;
        at += 1;
        let mut indices = Vec::with_capacity(count);
        for _ in 0..count {
            let index = if flags & 1 == 0 {
                at += 1;
                (*ipma.get(at - 1)? & 0x7F) as usize
            } else {
                at += 2;
                (be16(ipma, at - 2)? & 0x7FFF) as usize
            };
            indices.push(index);
        }
        let props = indices
            .into_iter()
            .filter_map(|i| i.checked_sub(1).and_then(|i| ipco.get(i)).copied())
            .collect();
        if of(id, props) {
            break;
        }
    }
    Some(())
}

/// The items `item` derives from through `dimg`, in order (a grid's tiles,
/// an `iden`'s one source).
fn derived(meta: &[([u8; 4], &[u8])], item: u32) -> Option<Vec<u32>> {
    let (version, _, iref) = full_box(find_box(meta, b"iref")?)?;
    let wide = version != 0;
    for (kind, payload) in boxes(iref) {
        if &kind != b"dimg" {
            continue;
        }
        let (from, at) = if wide {
            (be32(payload, 0)?, 4)
        } else {
            (be16(payload, 0)? as u32, 2)
        };
        let count = usize::from(be16(payload, at)?);
        if from != item || count == 0 {
            continue;
        }
        return (0..count)
            .map(|k| {
                if wide {
                    be32(payload, at + 2 + 4 * k)
                } else {
                    be16(payload, at + 2 + 2 * k).map(u32::from)
                }
            })
            .collect();
    }
    None
}

/// Whether any item `item` derives from carries a transformation of its own.
/// libheif applies each source's; asked for the coded planes it drops them
/// along with the primary's, which are all PIXL applies afterwards.
pub(super) fn sources_transform(meta: &[([u8; 4], &[u8])], item: u32) -> Option<bool> {
    let sources: HashSet<u32> = derived(meta, item)?.into_iter().collect();
    let mut transformed = false;
    each_item(meta, |id, props| {
        transformed = sources.contains(&id)
            && props
                .iter()
                .any(|(kind, _)| matches!(kind, b"irot" | b"imir" | b"clap"));
        transformed
    })?;
    Some(transformed)
}

/// The codec record describing the primary item's stream: its own `hvcC` or
/// `av1C`, or for a derived image (a grid) its first tile's, with the tile's
/// properties.
pub(super) fn codec_record<'a>(
    meta: &[([u8; 4], &'a [u8])],
    primary: &Props<'a>,
    primary_id: u32,
) -> Option<(Codec, &'a [u8], Props<'a>)> {
    let record = |props: &Props<'a>| {
        find_box(props, b"hvcC")
            .map(|p| (Codec::Hevc, p))
            .or_else(|| find_box(props, b"av1C").map(|p| (Codec::Av1, p)))
    };
    if let Some((codec, payload)) = record(primary) {
        return Some((codec, payload, Vec::new()));
    }
    let tile = item_properties(meta, *derived(meta, primary_id)?.first()?)?;
    let (codec, payload) = record(&tile)?;
    Some((codec, payload, tile))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Codec {
    Hevc,
    Av1,
}

/// A `colr` box's `nclx` among `props`, unless it is libheif's "undefined"
/// (2/2/2, full range), which libheif treats as no statement.
pub(super) fn nclx_full_range(props: &Props<'_>) -> Option<bool> {
    props
        .iter()
        .filter(|(kind, _)| kind == b"colr")
        .find_map(|(_, p)| {
            if p.len() < 11 || &p[..4] != b"nclx" {
                return None;
            }
            let codes = (be16(p, 4)?, be16(p, 6)?, be16(p, 8)?);
            let full = p[10] & 0x80 != 0;
            (codes != (2, 2, 2) || !full).then_some(full)
        })
}

// ── What the stream states ────────────────────────────────────────────────────

/// What a codec record says about the subsampling and the range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Stream {
    /// The chroma is halved horizontally (4:2:0, 4:2:2), and vertically too
    /// (4:2:0).
    pub(super) halved: (bool, bool),
    pub(super) siting: ChromaSiting,
    /// The range the stream itself states, when the record holds it (an
    /// HEVC SPS: `video_full_range_flag`, 0 when the VUI omits it).
    pub(super) full_range: Option<bool>,
}

/// The stream's subsampling, siting and range from its codec record; `None`
/// for 4:4:4, monochrome or a record that cannot be read.
pub(super) fn stream_of(codec: Codec, record: &[u8]) -> Option<Stream> {
    match codec {
        Codec::Hevc => {
            let sps = hevc_sps(record)?;
            let halved = match sps.chroma_format_idc {
                1 => (true, true),
                2 => (true, false),
                _ => return None,
            };
            let stated = (sps.chroma_format_idc == 1)
                .then_some(sps.chroma_loc)
                .flatten()
                .and_then(ChromaLocation::from_type);
            Some(Stream {
                halved,
                siting: stated.map_or(
                    ChromaSiting::Assumed(ChromaLocation::Centre),
                    ChromaSiting::Stated,
                ),
                full_range: Some(sps.full_range),
            })
        }
        Codec::Av1 => {
            // av1C: marker|version, profile|level, then tier, high bit depth,
            // twelve bit, monochrome, subsampling x, subsampling y and the
            // two-bit chroma_sample_position.
            let flags = *record.get(2)?;
            if flags & 0x10 != 0 {
                return None;
            }
            let halved = (flags & 0x08 != 0, flags & 0x04 != 0);
            let siting = match (halved, flags & 0x03) {
                ((true, true), 1) => ChromaSiting::Stated(ChromaLocation::Left),
                ((true, true), 2) => ChromaSiting::Stated(ChromaLocation::TopLeft),
                ((true, _), _) => ChromaSiting::Assumed(ChromaLocation::Centre),
                _ => return None,
            };
            Some(Stream {
                halved,
                siting,
                full_range: None,
            })
        }
    }
}

/// The chroma siting a reader of `data` uses for its primary image: what the
/// stream states, or the centre it assumes. `None` for a picture that is not
/// subsampled, or one whose stream PIXL does not read (neither HEVC nor AV1).
pub(crate) fn siting(data: &[u8]) -> Option<ChromaSiting> {
    let meta = meta_boxes(data)?;
    let primary = primary_item(&meta)?;
    let props = item_properties(&meta, primary)?;
    let (codec, record, _) = codec_record(&meta, &props, primary)?;
    Some(stream_of(codec, record)?.siting)
}

/// What PIXL reads of an HEVC sequence parameter set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Sps {
    pub(super) chroma_format_idc: u32,
    pub(super) full_range: bool,
    /// `chroma_sample_loc_type_top_field`, when the VUI states it.
    pub(super) chroma_loc: Option<u32>,
}

/// The first SPS in an `hvcC`, read as far as the VUI's chroma location
/// (H.265 7.3.2.2, E.2.1).
fn hevc_sps(hvcc: &[u8]) -> Option<Sps> {
    let arrays = *hvcc.get(22)?;
    let mut at = 23usize;
    for _ in 0..arrays {
        let kind = *hvcc.get(at)? & 0x3F;
        let count = be16(hvcc, at + 1)?;
        at += 3;
        for _ in 0..count {
            let len = be16(hvcc, at)? as usize;
            let nal = hvcc.get(at + 2..at + 2 + len)?;
            at += 2 + len;
            if kind == 33 {
                return parse_sps(&unescape(nal.get(2..)?));
            }
        }
    }
    None
}

/// A NAL unit's payload with its emulation-prevention bytes taken out.
pub(super) fn unescape(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &b in nal {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// A big-endian bit reader with H.265's exp-Golomb codes.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn u(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = *self.data.get(self.at >> 3)?;
            v = (v << 1) | u32::from((byte >> (7 - (self.at & 7))) & 1);
            self.at += 1;
        }
        Some(v)
    }

    fn flag(&mut self) -> Option<bool> {
        Some(self.u(1)? == 1)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        self.at += n;
        (self.at <= self.data.len() * 8).then_some(())
    }

    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some(((1u64 << zeros) - 1 + u64::from(self.u(zeros)?)) as u32)
    }

    fn se(&mut self) -> Option<()> {
        self.ue().map(drop)
    }
}

pub(super) fn parse_sps(rbsp: &[u8]) -> Option<Sps> {
    let mut b = Bits { data: rbsp, at: 0 };
    b.u(4)?; // sps_video_parameter_set_id
    let sub_layers = b.u(3)?; // sps_max_sub_layers_minus1
    b.u(1)?;
    // profile_tier_level(1, sub_layers): the general profile and level (96
    // bits), then the sub-layer flags and whatever they announce.
    b.skip(96)?;
    let mut present = Vec::new();
    for _ in 0..sub_layers {
        present.push((b.flag()?, b.flag()?));
    }
    if sub_layers > 0 {
        b.skip(2 * (8 - sub_layers as usize))?;
    }
    for (profile, level) in present {
        b.skip(if profile { 88 } else { 0 } + if level { 8 } else { 0 })?;
    }
    b.ue()?; // sps_seq_parameter_set_id
    let chroma_format_idc = b.ue()?;
    if chroma_format_idc == 3 {
        b.u(1)?;
    }
    b.ue()?;
    b.ue()?; // the picture's width and height
    if b.flag()? {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    b.ue()?;
    b.ue()?; // the bit depths
    let poc_lsb_bits = b.ue()? + 4;
    let ordering_for_all = b.flag()?;
    for _ in (if ordering_for_all { 0 } else { sub_layers })..=sub_layers {
        b.ue()?;
        b.ue()?;
        b.ue()?;
    }
    for _ in 0..6 {
        b.ue()?; // block sizes and transform depths
    }
    if b.flag()? && b.flag()? {
        // scaling_list_data()
        for size in 0..4u32 {
            let step = if size == 3 { 3 } else { 1 };
            for _ in (0..6).step_by(step) {
                if !b.flag()? {
                    b.ue()?;
                } else {
                    if size > 1 {
                        b.se()?;
                    }
                    for _ in 0..64.min(1u32 << (4 + (size << 1))) {
                        b.se()?;
                    }
                }
            }
        }
    }
    b.u(2)?; // amp, sample adaptive offset
    if b.flag()? {
        b.u(8)?;
        b.ue()?;
        b.ue()?;
        b.u(1)?; // pcm
    }
    // st_ref_pic_set(i) for each set: the counts each set holds are needed
    // to read the next one that predicts from it.
    let sets = b.ue()?;
    let mut deltas: Vec<u32> = Vec::new();
    for i in 0..sets {
        if i != 0 && b.flag()? {
            b.u(1)?;
            b.ue()?;
            let mut count = 0;
            for _ in 0..=*deltas.last()? {
                let used = b.flag()?;
                if used || b.flag()? {
                    count += 1;
                }
            }
            deltas.push(count);
        } else {
            let pics = b.ue()?.checked_add(b.ue()?)?;
            if pics > 64 {
                return None;
            }
            for _ in 0..pics {
                b.ue()?;
                b.u(1)?;
            }
            deltas.push(pics);
        }
    }
    if b.flag()? {
        for _ in 0..b.ue()? {
            b.u(poc_lsb_bits)?;
            b.u(1)?;
        }
    }
    b.u(2)?; // temporal MVP, strong intra smoothing
    let mut sps = Sps {
        chroma_format_idc,
        full_range: false,
        chroma_loc: None,
    };
    if !b.flag()? {
        return Some(sps);
    }
    // vui_parameters()
    if b.flag()? && b.u(8)? == 255 {
        b.u(32)?;
    }
    if b.flag()? {
        b.u(1)?;
    }
    if b.flag()? {
        b.u(3)?;
        sps.full_range = b.flag()?;
        if b.flag()? {
            b.u(24)?;
        }
    }
    if b.flag()? {
        sps.chroma_loc = Some(b.ue()?);
        b.ue()?;
    }
    Some(sps)
}
