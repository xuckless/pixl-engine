//! SVG shapes painted through a mask, and the same graphs with the plan's
//! bound on what a composite lays (`Op::ink`) defeated.

use pixl_engine::graph::nodes::planes::plane_combine::PlaneCombine;
use pixl_engine::graph::{Graph, Input, Node, NodeKind, Uid};
use pixl_engine::{
    MaskMode, Resampler, Source, SvgFonts, SvgImportRequest, UnknownFamily, import_svg,
};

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

/// `graph` with every mask passed through a `PlaneCombine` that adds it to
/// nothing: the same plane, of which the plan knows no ink, so a composite asks
/// what it lays over the whole rectangle.
pub fn unbounded(graph: &Graph) -> Graph {
    let mut graph = graph.clone();
    let mut wraps = Vec::new();
    for n in &mut graph.nodes {
        if let NodeKind::Subgraph(s) = &mut *n.kind {
            *s.graph = unbounded(&s.graph);
        }
        for input in n.inputs.iter_mut().filter(|i| i.port == "mask") {
            let uid = Uid::derive(n.uid, "whole");
            wraps.push(Node {
                uid,
                name: String::new(),
                kind: NodeKind::PlaneCombine(PlaneCombine {
                    mode: MaskMode::Add,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "layer".into(),
                    from: input.from,
                }],
            });
            input.from = uid;
        }
    }
    graph.nodes.extend(wraps);
    graph
}
