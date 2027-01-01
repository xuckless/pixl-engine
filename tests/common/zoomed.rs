//! SVG shapes painted through a mask.

use pixl_engine::graph::{Graph, Uid};
use pixl_engine::{Resampler, Source, SvgFonts, SvgImportRequest, UnknownFamily, import_svg};

const DEFS: &str = r##"<defs>
  <linearGradient id="l"><stop offset="0" stop-color="#f00"/><stop offset="1" stop-color="#00f" stop-opacity="0.5"/></linearGradient>
  <radialGradient id="r"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#080"/></radialGradient>
  <clipPath id="c"><circle cx="30" cy="30" r="12"/></clipPath>
</defs>
<rect width="100" height="80" fill="#222"/>"##;

/// The name, and what is drawn over a dark page of 100 × 80.
const CASES: [(&str, &str); 8] = [
    (
        "linear",
        r##"<rect x="10" y="10" width="20" height="10" fill="url(#l)"/>"##,
    ),
    (
        "radial",
        r##"<circle cx="60.5" cy="40.25" r="17.3" fill="url(#r)"/>"##,
    ),
    (
        "stroke",
        r##"<path d="M10 60 C 30 20, 50 90, 80 50" fill="none" stroke="url(#l)" stroke-width="5"/>"##,
    ),
    (
        "clipped",
        r##"<rect x="15" y="20" width="40" height="30" fill="url(#r)" clip-path="url(#c)"/>"##,
    ),
    (
        "group_opacity",
        r##"<g opacity="0.5"><rect x="40" y="10" width="30" height="20" fill="url(#l)"/><circle cx="55" cy="25" r="9" fill="url(#r)"/></g>"##,
    ),
    (
        "rotated",
        r##"<rect x="30" y="30" width="30" height="8" transform="rotate(33 45 34)" fill="url(#l)"/>"##,
    ),
    (
        "half_off",
        r##"<rect x="-15" y="65" width="40" height="40" fill="url(#r)"/>"##,
    ),
    (
        "off_page",
        r##"<rect x="200" y="200" width="10" height="10" fill="url(#l)"/>"##,
    ),
];

/// Each case's name and graph; its picture is the output `picture`.
pub fn cases() -> Vec<(&'static str, Graph)> {
    CASES
        .into_iter()
        .map(|(name, body)| {
            let source = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 80">{DEFS}{body}</svg>"#
            );
            let asked = SvgImportRequest {
                source: Source::Bytes(source.into_bytes()),
                threads: 2,
                limits: None,
                cancel: None,
                resampler: Resampler::Bilinear,
                fonts: SvgFonts {
                    families: Vec::new(),
                    unknown: UnknownFamily::Refuse,
                },
            };
            let report = import_svg(asked, Uid(1)).expect(name);
            assert_eq!(report.skipped, Vec::<String>::new(), "{name}");
            (name, report.graph)
        })
        .collect()
}
