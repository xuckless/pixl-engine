//! Gain-map metadata as XMP: Adobe's `hdrgm` namespace (what UltraHDR v1 and
//! Lightroom write), the Google container directory that lists the images of
//! an UltraHDR JPEG, and Apple's `HDRGainMap` properties.
//!
//! A property is read as an attribute (`hdrgm:GainMapMax="2.3"`), an element
//! (`<hdrgm:GainMapMax>2.3</hdrgm:GainMapMax>`) or, per channel, an
//! `rdf:Seq` of three `rdf:li` inside the element. A scanner, not an XML
//! parser: these packets are small and machine-written, and a malformed one
//! is simply not a gain map.

use super::Metadata;
use crate::error::PixlError;

pub(crate) const HDRGM_NS: &str = "http://ns.adobe.com/hdr-gain-map/1.0/";

/// The value(s) of `prefix:name`, as text: one for an attribute or a plain
/// element, one per `rdf:li` for a sequence.
fn property(xmp: &str, prefix: &str, name: &str) -> Option<Vec<String>> {
    let key = format!("{prefix}:{name}");
    let mut from = 0;
    while let Some(i) = xmp[from..].find(&key) {
        let at = from + i;
        let after = &xmp[at + key.len()..];
        let before = xmp[..at].chars().last();
        from = at + key.len();
        // Not the tail of a longer name (`hdrgm:GainMapMaxX`), nor a closing tag.
        if before == Some('/') {
            continue;
        }
        let rest = after.trim_start();
        if let Some(v) = rest.strip_prefix('=') {
            let v = v.trim_start();
            let quote = v.chars().next()?;
            if quote != '"' && quote != '\'' {
                continue;
            }
            let end = v[1..].find(quote)?;
            return Some(vec![v[1..1 + end].to_string()]);
        }
        if let Some(body) = after.strip_prefix('>') {
            let close = format!("</{key}>");
            let end = body.find(&close)?;
            let inner = &body[..end];
            if inner.contains("rdf:li") {
                let mut values = Vec::new();
                let mut rest = inner;
                while let Some(s) = rest.find("<rdf:li") {
                    let open_end = rest[s..].find('>')? + s + 1;
                    let close = rest[open_end..].find("</rdf:li>")? + open_end;
                    values.push(rest[open_end..close].trim().to_string());
                    rest = &rest[close..];
                }
                return Some(values);
            }
            return Some(vec![inner.trim().to_string()]);
        }
    }
    None
}

fn number(xmp: &str, prefix: &str, name: &str) -> Result<Option<[f32; 3]>, PixlError> {
    let Some(values) = property(xmp, prefix, name) else {
        return Ok(None);
    };
    let parsed: Result<Vec<f32>, _> = values.iter().map(|v| v.parse::<f32>()).collect();
    let parsed = parsed.map_err(|_| {
        PixlError::metadata(
            "gain map",
            format!("XMP {prefix}:{name} is not a number: {values:?}"),
        )
    })?;
    match parsed.as_slice() {
        [v] => Ok(Some([*v; 3])),
        [r, g, b] => Ok(Some([*r, *g, *b])),
        _ => Err(PixlError::metadata(
            "gain map",
            format!("XMP {prefix}:{name} has {} values", parsed.len()),
        )),
    }
}

/// Whether an XMP packet declares an `hdrgm` gain map (its `Version`).
pub(crate) fn has_hdrgm(xmp: &str) -> bool {
    property(xmp, "hdrgm", "Version").is_some()
}

/// The `hdrgm` metadata in a gain map image's XMP, with Adobe's defaults for
/// what is left out (`GainMapMin` 0, `Gamma` 1, offsets 1/64,
/// `HDRCapacityMin` 0, an SDR base). `GainMapMax` and `HDRCapacityMax` are
/// required. `None` when the packet has no `hdrgm:Version`.
pub(crate) fn parse_hdrgm(xmp: &str) -> Result<Option<Metadata>, PixlError> {
    if !has_hdrgm(xmp) {
        return Ok(None);
    }
    let required = |name: &str| -> Result<[f32; 3], PixlError> {
        number(xmp, "hdrgm", name)?
            .ok_or_else(|| PixlError::metadata("gain map", format!("XMP hdrgm has no {name}")))
    };
    let max = required("GainMapMax")?;
    let capacity_max = required("HDRCapacityMax")?[0];
    let min = number(xmp, "hdrgm", "GainMapMin")?.unwrap_or([0.0; 3]);
    let gamma = number(xmp, "hdrgm", "Gamma")?.unwrap_or([1.0; 3]);
    let offset_sdr = number(xmp, "hdrgm", "OffsetSDR")?.unwrap_or([1.0 / 64.0; 3]);
    let offset_hdr = number(xmp, "hdrgm", "OffsetHDR")?.unwrap_or([1.0 / 64.0; 3]);
    let capacity_min = number(xmp, "hdrgm", "HDRCapacityMin")?.map_or(0.0, |v| v[0]);
    let base_is_hdr = property(xmp, "hdrgm", "BaseRenditionIsHDR")
        .and_then(|v| v.first().cloned())
        .is_some_and(|v| v.eq_ignore_ascii_case("true"));
    let multichannel = [min, max, gamma, offset_sdr, offset_hdr]
        .iter()
        .any(|a| a[0] != a[1] || a[1] != a[2]);
    // The base's offset is the SDR one when the base is SDR.
    let (offset_base, offset_alternate, base_headroom, alternate_headroom) = if base_is_hdr {
        (offset_hdr, offset_sdr, capacity_max, capacity_min)
    } else {
        (offset_sdr, offset_hdr, capacity_min, capacity_max)
    };
    let m = Metadata {
        multichannel,
        // `hdrgm` has no alternate colour description: the base's it is.
        use_base_colour_space: true,
        base_headroom,
        alternate_headroom,
        min,
        max,
        gamma,
        offset_base,
        offset_alternate,
        formula: super::Formula::Iso21496,
    };
    m.check()?;
    Ok(Some(m))
}

/// Apple's legacy map: its `HDRGainMapVersion`, and the headroom in stops
/// when the XMP states it. `HDRGainMapHeadroom` (from map version 2) is a
/// ratio of peak to SDR white, not stops — an iPhone's 4.907274 beside an
/// ISO headroom of 2.2949 stops, and what libultrahdr reads as the maximum
/// content boost — so the stops are its log2.
pub(crate) fn apple(xmp: &str) -> Option<(u32, Option<f32>)> {
    let version = property(xmp, "HDRGainMap", "HDRGainMapVersion")?
        .first()?
        .parse::<u32>()
        .ok()?;
    let headroom = property(xmp, "HDRGainMap", "HDRGainMapHeadroom")
        .and_then(|v| v.first()?.parse::<f32>().ok())
        .filter(|h| h.is_finite() && *h >= 1.0)
        .map(f32::log2);
    Some((version, headroom))
}

fn list(v: [f32; 3], multichannel: bool) -> String {
    if multichannel {
        format!(
            "<rdf:Seq><rdf:li>{}</rdf:li><rdf:li>{}</rdf:li><rdf:li>{}</rdf:li></rdf:Seq>",
            v[0], v[1], v[2]
        )
    } else {
        v[0].to_string()
    }
}

/// The gain map image's XMP: every `hdrgm` property, as elements (a
/// sequence per channel for a multichannel map).
pub(crate) fn serialize_hdrgm(m: &Metadata) -> String {
    let (offset_sdr, offset_hdr, capacity_min, capacity_max) = if m.base_is_hdr() {
        (
            m.offset_alternate,
            m.offset_base,
            m.alternate_headroom,
            m.base_headroom,
        )
    } else {
        (
            m.offset_base,
            m.offset_alternate,
            m.base_headroom,
            m.alternate_headroom,
        )
    };
    let mc = m.multichannel;
    format!(
        concat!(
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"PIXL\">",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
            "<rdf:Description rdf:about=\"\" xmlns:hdrgm=\"{ns}\">",
            "<hdrgm:Version>1.0</hdrgm:Version>",
            "<hdrgm:GainMapMin>{min}</hdrgm:GainMapMin>",
            "<hdrgm:GainMapMax>{max}</hdrgm:GainMapMax>",
            "<hdrgm:Gamma>{gamma}</hdrgm:Gamma>",
            "<hdrgm:OffsetSDR>{osdr}</hdrgm:OffsetSDR>",
            "<hdrgm:OffsetHDR>{ohdr}</hdrgm:OffsetHDR>",
            "<hdrgm:HDRCapacityMin>{cmin}</hdrgm:HDRCapacityMin>",
            "<hdrgm:HDRCapacityMax>{cmax}</hdrgm:HDRCapacityMax>",
            "<hdrgm:BaseRenditionIsHDR>{base}</hdrgm:BaseRenditionIsHDR>",
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        ),
        ns = HDRGM_NS,
        min = list(m.min, mc),
        max = list(m.max, mc),
        gamma = list(m.gamma, mc),
        osdr = list(offset_sdr, mc),
        ohdr = list(offset_hdr, mc),
        cmin = capacity_min,
        cmax = capacity_max,
        base = if m.base_is_hdr() { "True" } else { "False" },
    )
}

/// The primary image's XMP in an UltraHDR JPEG: `hdrgm:Version` and the
/// container directory naming the gain map and its length.
pub(crate) fn serialize_primary(map_length: usize) -> String {
    format!(
        concat!(
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"PIXL\">",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
            "<rdf:Description rdf:about=\"\"",
            " xmlns:Container=\"http://ns.google.com/photos/1.0/container/\"",
            " xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\"",
            " xmlns:hdrgm=\"{ns}\" hdrgm:Version=\"1.0\">",
            "<Container:Directory><rdf:Seq>",
            "<rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"Primary\" Item:Mime=\"image/jpeg\"/></rdf:li>",
            "<rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"GainMap\" Item:Mime=\"image/jpeg\" Item:Length=\"{len}\"/></rdf:li>",
            "</rdf:Seq></Container:Directory>",
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        ),
        ns = HDRGM_NS,
        len = map_length,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_form_of_a_property_is_read() {
        let attrs = r#"<rdf:Description hdrgm:Version="1.0" hdrgm:GainMapMax="2.5" hdrgm:HDRCapacityMax='2.5'/>"#;
        let m = parse_hdrgm(attrs).unwrap().unwrap();
        assert_eq!(m.max, [2.5; 3]);
        assert_eq!(m.offset_base, [1.0 / 64.0; 3], "Adobe's default offset");
        assert!(!m.multichannel && !m.base_is_hdr());
        let seq = "<hdrgm:Version>1.0</hdrgm:Version><hdrgm:GainMapMax><rdf:Seq><rdf:li>1</rdf:li><rdf:li>2</rdf:li><rdf:li>3</rdf:li></rdf:Seq></hdrgm:GainMapMax><hdrgm:HDRCapacityMax>3</hdrgm:HDRCapacityMax>";
        let m = parse_hdrgm(seq).unwrap().unwrap();
        assert_eq!(m.max, [1.0, 2.0, 3.0]);
        assert!(m.multichannel);
        assert!(parse_hdrgm("<x/>").unwrap().is_none());
        assert!(
            parse_hdrgm(r#"hdrgm:Version="1.0""#).is_err(),
            "GainMapMax is required"
        );
    }

    #[test]
    fn what_is_written_reads_back() {
        for multichannel in [false, true] {
            let m = Metadata {
                multichannel,
                use_base_colour_space: true,
                base_headroom: 0.0,
                alternate_headroom: 2.25,
                min: if multichannel {
                    [-0.5, 0.0, 0.25]
                } else {
                    [-0.5; 3]
                },
                max: [2.25; 3],
                gamma: [1.0; 3],
                offset_base: [0.015625; 3],
                offset_alternate: [0.015625; 3],
                formula: crate::gainmap::Formula::Iso21496,
            };
            let back = parse_hdrgm(&serialize_hdrgm(&m)).unwrap().unwrap();
            assert_eq!(back, m);
        }
        assert!(has_hdrgm(&serialize_primary(1234)));
        assert!(serialize_primary(1234).contains("Item:Length=\"1234\""));
    }

    #[test]
    fn apples_properties_are_read() {
        let v2 = "<HDRGainMap:HDRGainMapVersion>131072</HDRGainMap:HDRGainMapVersion>\n<HDRGainMap:HDRGainMapHeadroom>4.532783</HDRGainMap:HDRGainMapHeadroom>";
        let (version, stops) = apple(v2).unwrap();
        assert_eq!(version, 131072);
        assert!(
            (stops.unwrap() - 4.532783f32.log2()).abs() < 1e-6,
            "a ratio, read as stops"
        );
        let v1 = "<HDRGainMap:HDRGainMapVersion>65536</HDRGainMap:HDRGainMapVersion>";
        assert_eq!(apple(v1), Some((65536, None)));
        assert_eq!(apple("<x/>"), None);
    }
}
