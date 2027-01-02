//! `filter`: `<filter>` elements (Filter Effects 1) and the CSS filter
//! functions, each one `SvgFilter` node over what the element draws. A filter
//! that cannot be taken whole is listed and not applied.

use super::*;
use crate::graph::Op;
use crate::graph::nodes::effects::svg_filter::{
    Convolve, EdgeMode, FilterBlend, FilterChannel, FilterIn, FilterOp, FilterOperator,
    FilterSpace, FilterStep, Morphology, SvgFilter, TransferFunction,
};
use crate::graph::nodes::effects::svg_light::{
    Light, Lighting, Reflection, Turbulence, TurbulenceKind,
};

const BLENDS: [(&str, FilterBlend); 16] = [
    ("normal", FilterBlend::Normal),
    ("multiply", FilterBlend::Multiply),
    ("screen", FilterBlend::Screen),
    ("overlay", FilterBlend::Overlay),
    ("darken", FilterBlend::Darken),
    ("lighten", FilterBlend::Lighten),
    ("color-dodge", FilterBlend::ColorDodge),
    ("color-burn", FilterBlend::ColorBurn),
    ("hard-light", FilterBlend::HardLight),
    ("soft-light", FilterBlend::SoftLight),
    ("difference", FilterBlend::Difference),
    ("exclusion", FilterBlend::Exclusion),
    ("hue", FilterBlend::Hue),
    ("saturation", FilterBlend::Saturation),
    ("color", FilterBlend::Color),
    ("luminosity", FilterBlend::Luminosity),
];

const OPERATORS: [(&str, FilterOperator); 7] = [
    ("over", FilterOperator::Over),
    ("in", FilterOperator::In),
    ("out", FilterOperator::Out),
    ("atop", FilterOperator::Atop),
    ("xor", FilterOperator::Xor),
    ("lighter", FilterOperator::Lighter),
    ("arithmetic", FilterOperator::Arithmetic([0.0; 4])),
];

const EDGES: [(&str, EdgeMode); 3] = [
    ("duplicate", EdgeMode::Duplicate),
    ("wrap", EdgeMode::Wrap),
    ("none", EdgeMode::None),
];

const CHANNELS: [(&str, FilterChannel); 4] = [
    ("R", FilterChannel::R),
    ("G", FilterChannel::G),
    ("B", FilterChannel::B),
    ("A", FilterChannel::A),
];

const MORPHOLOGIES: [(&str, Morphology); 2] =
    [("erode", Morphology::Erode), ("dilate", Morphology::Dilate)];

/// Why a filter is not applied.
enum Stop {
    /// Listed in the report; the element is drawn without it.
    Listed(String),
    /// The import is refused.
    Refused(PixlError),
}

impl From<PixlError> for Stop {
    fn from(e: PixlError) -> Stop {
        Stop::Refused(e)
    }
}

fn not_applied(why: impl Into<String>) -> Stop {
    Stop::Listed(why.into())
}

/// One item of a `filter` value as a node: its payload and its `image`
/// inputs. `None` for one whose result is nothing.
type Job = Option<(SvgFilter, Vec<Uid>)>;

/// `saturate`'s matrix (`feColorMatrix`).
fn saturation(s: f64) -> [f64; 9] {
    [
        0.213 + 0.787 * s,
        0.715 - 0.715 * s,
        0.072 - 0.072 * s,
        0.213 - 0.213 * s,
        0.715 + 0.285 * s,
        0.072 - 0.072 * s,
        0.213 - 0.213 * s,
        0.715 - 0.715 * s,
        0.072 + 0.928 * s,
    ]
}

/// `hueRotate`'s matrix, by degrees.
fn hue_rotation(degrees: f64) -> [f64; 9] {
    let (s, c) = degrees.to_radians().sin_cos();
    [
        0.213 + c * 0.787 - s * 0.213,
        0.715 - c * 0.715 - s * 0.715,
        0.072 - c * 0.072 + s * 0.928,
        0.213 - c * 0.213 + s * 0.143,
        0.715 + c * 0.285 + s * 0.140,
        0.072 - c * 0.072 - s * 0.283,
        0.213 - c * 0.213 - s * 0.787,
        0.715 - c * 0.715 + s * 0.715,
        0.072 + c * 0.928 + s * 0.072,
    ]
}

/// A colour matrix that leaves alpha as it is.
fn colour_only(m: [f64; 9]) -> [f32; 20] {
    let m = m.map(|v| v as f32);
    [
        m[0], m[1], m[2], 0.0, 0.0, //
        m[3], m[4], m[5], 0.0, 0.0, //
        m[6], m[7], m[8], 0.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, 0.0,
    ]
}

/// The same function on R, G and B; alpha as it is.
fn on_colour(f: TransferFunction) -> [TransferFunction; 4] {
    [f.clone(), f.clone(), f, TransferFunction::Identity]
}

/// `name(arguments)` after one another, as a CSS `filter` value lists them.
fn functions(value: &str) -> Option<Vec<(&str, &str)>> {
    let mut rest = value.trim();
    let mut out = Vec::new();
    while !rest.is_empty() {
        let open = rest.find('(')?;
        let mut depth = 0usize;
        let close = rest[open..].char_indices().find(|(_, c)| {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            depth == 0
        })?;
        out.push((rest[..open].trim(), rest[open + 1..open + close.0].trim()));
        rest = rest[open + close.0 + 1..].trim_start();
    }
    Some(out)
}

/// The words of `args`, a colour function's arguments kept with its name.
fn words(args: &str) -> Vec<&str> {
    let mut depth = 0i32;
    args.split(|c: char| {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        depth == 0 && c.is_whitespace()
    })
    .filter(|w| !w.is_empty())
    .collect()
}

/// `feDropShadow`, and `drop-shadow()`: the alpha of `input` blurred, moved,
/// filled with `colour` and laid under `input`.
struct Shadow {
    input: FilterIn,
    /// Canvas pixels.
    by: [f32; 2],
    sigma: [f32; 2],
    /// Straight sRGB and alpha.
    colour: [f32; 4],
    space: FilterSpace,
    /// The rectangle of the steps between, and of the last.
    between: [f32; 4],
    rect: [f32; 4],
}

impl Shadow {
    fn push(self, steps: &mut Vec<FilterStep>) {
        let space = self.space;
        let mut add = |op: FilterOp, rect: [f32; 4]| {
            steps.push(FilterStep { rect, space, op });
            FilterIn::Step(steps.len() as u32 - 1)
        };
        let alpha = match self.input {
            FilterIn::Source | FilterIn::SourceAlpha => FilterIn::SourceAlpha,
            input @ FilterIn::Step(_) => {
                let mut matrix = [0.0; 20];
                matrix[18] = 1.0;
                add(FilterOp::ColourMatrix { input, matrix }, self.between)
            }
        };
        let blurred = add(
            FilterOp::Blur {
                input: alpha,
                sigma: self.sigma,
                edge: EdgeMode::None,
            },
            self.between,
        );
        let moved = add(
            FilterOp::Offset {
                input: blurred,
                by: self.by,
            },
            self.between,
        );
        let flood = add(
            FilterOp::Flood {
                colour: self.colour,
            },
            self.between,
        );
        let shade = add(
            FilterOp::Composite {
                input: flood,
                under: moved,
                operator: FilterOperator::In,
            },
            self.between,
        );
        add(
            FilterOp::Merge {
                inputs: vec![shade, self.input],
            },
            self.rect,
        );
    }
}

/// What the primitives of one `<filter>` are measured by.
struct Units {
    /// The element's user space on the canvas: a positive scale and a move.
    aff: Aff,
    /// What one unit of `primitiveUnits` is across, down and in depth, and
    /// where its positions start.
    unit: [f64; 3],
    from: [f64; 2],
}

impl Units {
    fn rect(&self, area: BBox) -> [f32; 4] {
        let lo = self.aff.apply(area.lo);
        [
            lo[0],
            lo[1],
            (area.w() * self.aff.a).max(0.0),
            (area.h() * self.aff.d).max(0.0),
        ]
        .map(|v| v as f32)
    }

    /// Lengths across and down, canvas pixels.
    fn lengths(&self, [x, y]: [f64; 2]) -> [f32; 2] {
        [
            (x * self.unit[0] * self.aff.a) as f32,
            (y * self.unit[1] * self.aff.d) as f32,
        ]
    }

    /// A height, canvas pixels.
    fn depth(&self, z: f64) -> f32 {
        (z * self.unit[2] * (self.aff.a * self.aff.d).sqrt()) as f32
    }

    /// A point, canvas pixels.
    fn point(&self, [x, y, z]: [f64; 3]) -> [f32; 3] {
        let [px, py] = self.aff.apply([
            self.from[0] + x * self.unit[0],
            self.from[1] + y * self.unit[1],
        ]);
        [px as f32, py as f32, self.depth(z)]
    }
}

impl Imp<'_> {
    /// What `idx` draws, `content`, through its `filter` value.
    pub(super) fn filtered(
        &mut self,
        idx: usize,
        value: &str,
        style: &Style,
        aff: Aff,
        content: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        let jobs = match self.jobs(idx, value, style, aff) {
            Ok(jobs) => jobs,
            Err(Stop::Refused(e)) => return Err(e),
            Err(Stop::Listed(why)) => {
                let msg = format!("{}: filter `{value}` is not applied: {why}", self.desc(idx));
                self.note(msg);
                return Ok(content);
            }
        };
        let mut top = content;
        for job in jobs {
            let Some((filter, images)) = job else {
                top = None;
                continue;
            };
            let source = match top {
                Some(t) => t,
                None => {
                    let path = self.next_path();
                    blank(self.canvas, &path, &mut self.b)
                }
            };
            let mut inputs = vec![("source", source)];
            inputs.extend(images.into_iter().map(|i| ("image", i)));
            let cut = self.node(NodeKind::SvgFilter(filter), &inputs);
            // A filter's picture ends at its region; an element's is the canvas.
            let path = self.next_path();
            let under = blank(self.canvas, &path, &mut self.b);
            top = Some(self.composite(cut, Some(under), None, (Blend::NORMAL, 1.0)));
        }
        Ok(top)
    }

    fn jobs(&mut self, idx: usize, value: &str, style: &Style, aff: Aff) -> Result<Vec<Job>, Stop> {
        if aff.b != 0.0 || aff.c != 0.0 || aff.a <= 0.0 || aff.d <= 0.0 {
            return Err(not_applied(
                "filters under a rotation, shear or mirroring are not imported",
            ));
        }
        let items = functions(value).ok_or_else(|| not_applied("it is not a list of filters"))?;
        let mut jobs = Vec::with_capacity(items.len());
        for (name, args) in items {
            self.tick()?;
            let job = if name.eq_ignore_ascii_case("url") {
                let id = args.trim_matches(|c| c == '"' || c == '\'');
                let def = id
                    .strip_prefix('#')
                    .and_then(|id| self.by_id.get(id).copied())
                    .filter(|d| self.name_of(*d) == "filter")
                    .ok_or_else(|| not_applied("it names no <filter> of this document"))?;
                self.filter_element(idx, def, aff)?
            } else {
                Some((self.function(name, args, style, aff)?, Vec::new()))
            };
            if let Some((filter, _)) = &job {
                filter.validate().map_err(|e| not_applied(e.to_string()))?;
                self.spend(filter.steps.len() * std::mem::size_of::<FilterStep>())?;
            }
            jobs.push(job);
        }
        Ok(jobs)
    }

    /// One CSS filter function, on sRGB code values over the whole canvas.
    fn function(&self, name: &str, args: &str, style: &Style, aff: Aff) -> Result<SvgFilter, Stop> {
        let bad = || not_applied(format!("{name}({args}) is not read"));
        let amount = |or: f64| -> Result<f64, Stop> {
            if args.is_empty() {
                return Ok(or);
            }
            parse_offset(args).filter(|v| *v >= 0.0).ok_or_else(bad)
        };
        let length = |v: &str| parse_plain_length(v).ok_or_else(bad);
        let space = FilterSpace::Srgb;
        let region = [0.0, 0.0, self.canvas.0 as f32, self.canvas.1 as f32];
        let input = FilterIn::Source;
        let matrix = |m| FilterOp::ColourMatrix {
            input,
            matrix: colour_only(m),
        };
        let transfer = |functions| FilterOp::Transfer { input, functions };
        let linear = |slope: f64, intercept: f64| {
            transfer(on_colour(TransferFunction::Linear {
                slope: slope as f32,
                intercept: intercept as f32,
            }))
        };
        let op = match name.to_ascii_lowercase().as_str() {
            "blur" => {
                let sigma = if args.is_empty() { 0.0 } else { length(args)? };
                FilterOp::Blur {
                    input,
                    sigma: [(sigma * aff.a) as f32, (sigma * aff.d) as f32],
                    edge: EdgeMode::None,
                }
            }
            "brightness" => linear(amount(1.0)?, 0.0),
            "contrast" => {
                let a = amount(1.0)?;
                linear(a, 0.5 - 0.5 * a)
            }
            "grayscale" => {
                let s = 1.0 - amount(1.0)?.min(1.0);
                matrix([
                    0.2126 + 0.7874 * s,
                    0.7152 - 0.7152 * s,
                    0.0722 - 0.0722 * s,
                    0.2126 - 0.2126 * s,
                    0.7152 + 0.2848 * s,
                    0.0722 - 0.0722 * s,
                    0.2126 - 0.2126 * s,
                    0.7152 - 0.7152 * s,
                    0.0722 + 0.9278 * s,
                ])
            }
            "sepia" => {
                let s = 1.0 - amount(1.0)?.min(1.0);
                matrix([
                    0.393 + 0.607 * s,
                    0.769 - 0.769 * s,
                    0.189 - 0.189 * s,
                    0.349 - 0.349 * s,
                    0.686 + 0.314 * s,
                    0.168 - 0.168 * s,
                    0.272 - 0.272 * s,
                    0.534 - 0.534 * s,
                    0.131 + 0.869 * s,
                ])
            }
            "saturate" => matrix(saturation(amount(1.0)?)),
            "hue-rotate" => {
                let degrees = match args {
                    "" | "0" => 0.0,
                    // A unit is required, as `Orient` reads one.
                    angle => match Orient::parse(angle) {
                        Some(Orient::Fixed(d)) if angle.ends_with(char::is_alphabetic) => d,
                        Some(Orient::Auto | Orient::AutoStartReverse | Orient::Fixed(_)) | None => {
                            return Err(bad());
                        }
                    },
                };
                matrix(hue_rotation(degrees))
            }
            "invert" => {
                let a = amount(1.0)?.min(1.0) as f32;
                transfer(on_colour(TransferFunction::Table(vec![a, 1.0 - a])))
            }
            "opacity" => {
                let a = amount(1.0)?.min(1.0) as f32;
                let keep = TransferFunction::Identity;
                transfer([
                    keep.clone(),
                    keep.clone(),
                    keep,
                    TransferFunction::Table(vec![0.0, a]),
                ])
            }
            "drop-shadow" => {
                let mut lengths = Vec::new();
                let mut colour = None;
                for word in words(args) {
                    match parse_plain_length(word) {
                        Some(v) => lengths.push(v),
                        None if colour.is_none() => {
                            colour =
                                Some(parse_colour_plain(word, Some(style.color)).ok_or_else(bad)?);
                        }
                        None => return Err(bad()),
                    }
                }
                let (dx, dy, sigma) = match lengths[..] {
                    [dx, dy] => (dx, dy, 0.0),
                    [dx, dy, sigma] => (dx, dy, sigma),
                    _ => return Err(bad()),
                };
                let (rgb, alpha) = colour.unwrap_or((style.color, 1.0));
                let mut steps = Vec::new();
                Shadow {
                    input,
                    by: [(dx * aff.a) as f32, (dy * aff.d) as f32],
                    sigma: [(sigma * aff.a) as f32, (sigma * aff.d) as f32],
                    colour: [rgb[0], rgb[1], rgb[2], alpha],
                    space,
                    between: region,
                    rect: region,
                }
                .push(&mut steps);
                return Ok(SvgFilter { region, steps });
            }
            _ => return Err(bad()),
        };
        Ok(SvgFilter {
            region,
            steps: vec![FilterStep {
                rect: region,
                space,
                op,
            }],
        })
    }

    /// The `<filter>` `def` on the element `idx`.
    fn filter_element(&mut self, idx: usize, def: usize, aff: Aff) -> Result<Job, Stop> {
        // What this one does not state, the one it names does.
        let chain = self.href_chain(def, |n| n == "filter")?;
        let first = |this: &Self, name: &str| chain.iter().find_map(|c| this.attr(*c, name));
        let by_box = first(self, "filterUnits").is_none_or(|v| v.trim() != "userSpaceOnUse");
        let prim_box =
            first(self, "primitiveUnits").is_some_and(|v| v.trim() == "objectBoundingBox");
        let bbox = if by_box || prim_box {
            self.own_box(idx)
                .ok_or_else(|| not_applied("the element's bounding box is not known"))?
        } else {
            self.viewport()
        };
        let of = if by_box { bbox } else { self.viewport() };
        let [x, y, w, h] = self.region(&chain, by_box, of, ["-10%", "-10%", "120%", "120%"]);
        if w <= 0.0 || h <= 0.0 {
            return Ok(None);
        }
        let region = BBox {
            lo: [x, y],
            hi: [x + w, y + h],
        };
        let diagonal = bbox.w().hypot(bbox.h()) / std::f64::consts::SQRT_2;
        let units = Units {
            aff,
            unit: if prim_box {
                [bbox.w(), bbox.h(), diagonal]
            } else {
                [1.0; 3]
            },
            from: if prim_box { bbox.lo } else { [0.0; 2] },
        };
        // The region cut to the canvas, which is all that is drawn.
        let [rx, ry, rw, rh] = units.rect(region);
        let (left, top) = (rx.max(0.0), ry.max(0.0));
        let right = (rx + rw).min(self.canvas.0 as f32);
        let bottom = (ry + rh).min(self.canvas.1 as f32);
        if !(right > left && bottom > top) {
            return Ok(None);
        }
        let drawn = chain
            .iter()
            .copied()
            .find(|c| !self.children_of(*c).is_empty());
        let mut steps: Vec<FilterStep> = Vec::new();
        // Each primitive's last step and subregion, and the names they have.
        let mut results: Vec<(u32, BBox)> = Vec::new();
        let mut named: HashMap<String, usize> = HashMap::new();
        let mut images = Vec::new();
        for prim in drawn.map_or(Vec::new(), |d| self.children_of(d)) {
            let name = self.name_of(prim).to_string();
            if matches!(
                name.as_str(),
                "title" | "desc" | "metadata" | "animate" | "set"
            ) {
                continue;
            }
            self.tick()?;
            self.spend(self.weight_of(prim))?;
            let last = results.len().checked_sub(1);
            let read =
                |this: &Self, node: usize, attr: &str| -> Result<(FilterIn, Option<BBox>), Stop> {
                    let of = |k: usize| (FilterIn::Step(results[k].0), Some(results[k].1));
                    let stated = this.attr(node, attr);
                    Ok(match stated.as_deref().map(str::trim) {
                        Some("SourceGraphic") => (FilterIn::Source, None),
                        Some("SourceAlpha") => (FilterIn::SourceAlpha, None),
                        Some(
                            other @ ("BackgroundImage" | "BackgroundAlpha" | "FillPaint"
                            | "StrokePaint"),
                        ) => return Err(not_applied(format!("the input {other} is not imported"))),
                        // A name no primitive before gives is as none stated.
                        other => other
                            .and_then(|n| named.get(n).copied())
                            .or(last)
                            .map_or((FilterIn::Source, None), of),
                    })
                };
            let reads: Vec<(FilterIn, Option<BBox>)> = match name.as_str() {
                "feFlood" | "feImage" | "feTurbulence" => Vec::new(),
                "feMerge" => self
                    .children_of(prim)
                    .into_iter()
                    .filter(|c| self.name_of(*c) == "feMergeNode")
                    .map(|c| read(self, c, "in"))
                    .collect::<Result<_, _>>()?,
                "feBlend" | "feComposite" | "feDisplacementMap" => {
                    vec![read(self, prim, "in")?, read(self, prim, "in2")?]
                }
                "feOffset"
                | "feGaussianBlur"
                | "feDropShadow"
                | "feColorMatrix"
                | "feComponentTransfer"
                | "feMorphology"
                | "feTile"
                | "feConvolveMatrix"
                | "feDiffuseLighting"
                | "feSpecularLighting" => {
                    vec![read(self, prim, "in")?]
                }
                other => return Err(not_applied(format!("<{other}> is not a filter primitive"))),
            };
            // The default subregion: what the inputs cover, or the whole
            // region where one is a keyword, there is none, or it is tiled.
            let union = reads
                .iter()
                .map(|r| r.1)
                .collect::<Option<Vec<_>>>()
                .and_then(|a| a.into_iter().reduce(BBox::with));
            let mut area = match union {
                Some(u) if name != "feTile" => u,
                _ => region,
            };
            let mut size = [area.w(), area.h()];
            for (i, attr) in ["x", "y", "width", "height"].into_iter().enumerate() {
                let Some(v) = self.attr(prim, attr) else {
                    continue;
                };
                let axis = i % 2;
                let v = if prim_box {
                    parse_offset(&v).map(|v| v * units.unit[axis])
                } else {
                    parse_user_length(&v, self.across(Some(axis)))
                }
                .ok_or_else(|| not_applied(format!("<{name}> {attr} is not read")))?;
                if i < 2 {
                    area.lo[axis] = units.from[axis] + v;
                } else {
                    size[axis] = v;
                }
            }
            area.hi = [area.lo[0] + size[0], area.lo[1] + size[1]];
            area = BBox {
                lo: [0, 1].map(|i| area.lo[i].max(region.lo[i])),
                hi: [0, 1].map(|i| area.hi[i].min(region.hi[i])),
            };
            let rect = units.rect(area);
            let space = match self.inherited(prim, "color-interpolation-filters") {
                Some(v) if v.trim() == "sRGB" => FilterSpace::Srgb,
                _ => FilterSpace::LinearRgb,
            };
            let input = |k: usize| reads[k].0;
            let op = match name.as_str() {
                "feFlood" => Some(FilterOp::Flood {
                    colour: self.filter_colour(
                        prim,
                        "flood-color",
                        Some("flood-opacity"),
                        [0.0; 3],
                    )?,
                }),
                "feOffset" => {
                    let [dx] = self.numbers(prim, "dx", [0.0])?;
                    let [dy] = self.numbers(prim, "dy", [0.0])?;
                    Some(FilterOp::Offset {
                        input: input(0),
                        by: units.lengths([dx, dy]),
                    })
                }
                "feGaussianBlur" => Some(FilterOp::Blur {
                    input: input(0),
                    sigma: units.lengths(self.pair(prim, "stdDeviation", 0.0)?),
                    edge: self.keyword(prim, "edgeMode", &EDGES, EdgeMode::None)?,
                }),
                "feDropShadow" => {
                    let [dx] = self.numbers(prim, "dx", [2.0])?;
                    let [dy] = self.numbers(prim, "dy", [2.0])?;
                    let sigma = self.pair(prim, "stdDeviation", 2.0)?;
                    if sigma.iter().any(|v| *v < 0.0) {
                        return Err(not_applied("a negative stdDeviation"));
                    }
                    Shadow {
                        input: input(0),
                        by: units.lengths([dx, dy]),
                        sigma: units.lengths(sigma),
                        colour: self.filter_colour(
                            prim,
                            "flood-color",
                            Some("flood-opacity"),
                            [0.0; 3],
                        )?,
                        space,
                        between: units.rect(region),
                        rect,
                    }
                    .push(&mut steps);
                    None
                }
                "feBlend" => Some(FilterOp::Blend {
                    input: input(0),
                    under: input(1),
                    mode: self.keyword(prim, "mode", &BLENDS, FilterBlend::Normal)?,
                }),
                "feComposite" => {
                    let mut operator =
                        self.keyword(prim, "operator", &OPERATORS, FilterOperator::Over)?;
                    if let FilterOperator::Arithmetic(k) = &mut operator {
                        for (k, attr) in k.iter_mut().zip(["k1", "k2", "k3", "k4"]) {
                            let [v] = self.numbers(prim, attr, [0.0])?;
                            *k = v as f32;
                        }
                    }
                    Some(FilterOp::Composite {
                        input: input(0),
                        under: input(1),
                        operator,
                    })
                }
                "feMerge" => Some(FilterOp::Merge {
                    inputs: reads.iter().map(|r| r.0).collect(),
                }),
                "feColorMatrix" => Some(FilterOp::ColourMatrix {
                    input: input(0),
                    matrix: self.colour_matrix(prim)?,
                }),
                "feComponentTransfer" => Some(FilterOp::Transfer {
                    input: input(0),
                    functions: self.transfer(prim)?,
                }),
                "feMorphology" => {
                    let radius = self.pair(prim, "radius", 0.0)?;
                    Some(FilterOp::Morphology {
                        input: input(0),
                        operator: self.keyword(
                            prim,
                            "operator",
                            &MORPHOLOGIES,
                            Morphology::Erode,
                        )?,
                        // A negative radius draws nothing, as 0 does.
                        radius: units.lengths(radius.map(|r| r.max(0.0))),
                    })
                }
                "feTile" => Some(FilterOp::Tile { input: input(0) }),
                "feImage" => {
                    images.push(self.filter_image(prim, aff, area)?);
                    Some(FilterOp::Image {
                        image: images.len() as u32 - 1,
                    })
                }
                "feDisplacementMap" => {
                    let [scale] = self.numbers(prim, "scale", [0.0])?;
                    let across = (scale * units.unit[0] * aff.a) as f32;
                    let down = (scale * units.unit[1] * aff.d) as f32;
                    Some(FilterOp::Displacement {
                        input: input(0),
                        map: input(1),
                        scale: [across, down],
                        x: self.keyword(prim, "xChannelSelector", &CHANNELS, FilterChannel::A)?,
                        y: self.keyword(prim, "yChannelSelector", &CHANNELS, FilterChannel::A)?,
                    })
                }
                "feConvolveMatrix" => Some(FilterOp::Convolve {
                    input: input(0),
                    convolve: self.convolve(prim, &units)?,
                }),
                "feTurbulence" => {
                    let frequency = self.pair(prim, "baseFrequency", 0.0)?;
                    let [octaves] = self.numbers(prim, "numOctaves", [1.0])?;
                    let [seed] = self.numbers(prim, "seed", [0.0])?;
                    let origin = aff.apply([0.0, 0.0]);
                    Some(FilterOp::Turbulence(Turbulence {
                        frequency: frequency.map(|v| v as f32),
                        octaves: octaves.max(0.0) as u32,
                        seed: seed as i32,
                        stitch: self.keyword(
                            prim,
                            "stitchTiles",
                            &[("stitch", true), ("noStitch", false)],
                            false,
                        )?,
                        kind: self.keyword(
                            prim,
                            "type",
                            &[
                                ("fractalNoise", TurbulenceKind::FractalNoise),
                                ("turbulence", TurbulenceKind::Turbulence),
                            ],
                            TurbulenceKind::Turbulence,
                        )?,
                        origin: origin.map(|v| v as f32),
                        scale: [aff.a as f32, aff.d as f32],
                    }))
                }
                // The two lighting primitives: the table above lets no other
                // name through.
                _ => Some(FilterOp::Lighting {
                    input: input(0),
                    lighting: self.lighting(prim, &units, name == "feSpecularLighting")?,
                }),
            };
            if let Some(op) = op {
                steps.push(FilterStep { rect, space, op });
            }
            if let Some(result) = self.attr(prim, "result") {
                named.insert(result.trim().to_string(), results.len());
            }
            results.push((steps.len() as u32 - 1, area));
        }
        if steps.is_empty() {
            // A filter with no primitive gives transparent black.
            steps.push(FilterStep {
                rect: units.rect(region),
                space: FilterSpace::LinearRgb,
                op: FilterOp::Flood { colour: [0.0; 4] },
            });
        }
        let region = [left, top, right - left, bottom - top];
        Ok(Some((SvgFilter { region, steps }, images)))
    }

    /// The property `name` of `idx` or the nearest ancestor that states it.
    fn inherited(&self, idx: usize, name: &str) -> Option<String> {
        let mut at = Some(idx);
        while let Some(i) = at {
            if let Some(v) = self.props_of(i).get(name)
                && v.trim() != "inherit"
            {
                return Some(v.to_string());
            }
            at = self.parent[i];
        }
        None
    }

    /// `N` numbers of the attribute `name`, `or` where it is not stated.
    fn numbers<const N: usize>(
        &self,
        idx: usize,
        name: &str,
        or: [f64; N],
    ) -> Result<[f64; N], Stop> {
        let Some(v) = self.attr(idx, name) else {
            return Ok(or);
        };
        <[f64; N]>::try_from(parse_numbers(&v))
            .map_err(|_| not_applied(format!("{name} `{v}` is not {N} number(s)")))
    }

    /// One number for both axes, or one each.
    fn pair(&self, idx: usize, name: &str, or: f64) -> Result<[f64; 2], Stop> {
        let Some(v) = self.attr(idx, name) else {
            return Ok([or; 2]);
        };
        match parse_numbers(&v)[..] {
            [a] => Ok([a; 2]),
            [a, b] => Ok([a, b]),
            _ => Err(not_applied(format!(
                "{name} `{v}` is not one or two numbers"
            ))),
        }
    }

    /// The value of `table` the attribute `name` states, `or` where none.
    fn keyword<T: Copy>(
        &self,
        idx: usize,
        name: &str,
        table: &[(&str, T)],
        or: T,
    ) -> Result<T, Stop> {
        let Some(v) = self.attr(idx, name) else {
            return Ok(or);
        };
        table
            .iter()
            .find(|(k, _)| *k == v.trim())
            .map(|(_, t)| *t)
            .ok_or_else(|| not_applied(format!("{name} `{v}` is not read")))
    }

    /// A flood's or a light's colour: sRGB code values, and the opacity.
    fn filter_colour(
        &self,
        idx: usize,
        colour: &str,
        opacity: Option<&str>,
        or: [f32; 3],
    ) -> Result<[f32; 4], Stop> {
        let props = self.props_of(idx);
        let (rgb, own) = match props.get(colour) {
            None => (or, 1.0),
            Some(v) => parse_colour_plain(v, Some(self.color_of(idx)))
                .ok_or_else(|| not_applied(format!("{colour} `{v}` is not read")))?,
        };
        let alpha = opacity
            .and_then(|o| props.get(o))
            .and_then(parse_alpha)
            .unwrap_or(1.0);
        Ok([rgb[0], rgb[1], rgb[2], own * alpha])
    }

    fn colour_matrix(&self, idx: usize) -> Result<[f32; 20], Stop> {
        let kind = self
            .attr(idx, "type")
            .unwrap_or_else(|| "matrix".to_string());
        Ok(match kind.trim() {
            "matrix" => {
                let mut identity = [0.0; 20];
                for row in 0..4 {
                    identity[row * 6] = 1.0;
                }
                self.numbers(idx, "values", identity)?.map(|v| v as f32)
            }
            "saturate" => colour_only(saturation(self.numbers(idx, "values", [1.0])?[0])),
            "hueRotate" => colour_only(hue_rotation(self.numbers(idx, "values", [0.0])?[0])),
            "luminanceToAlpha" => {
                let mut m = [0.0; 20];
                m[15..18].copy_from_slice(&[0.2125, 0.7154, 0.0721]);
                m
            }
            other => {
                return Err(not_applied(format!(
                    "feColorMatrix type `{other}` is not read"
                )));
            }
        })
    }

    fn transfer(&mut self, idx: usize) -> Result<[TransferFunction; 4], Stop> {
        let mut out = [(); 4].map(|()| TransferFunction::Identity);
        for c in self.children_of(idx) {
            let name = self.name_of(c).to_string();
            let Some(channel) = ["feFuncR", "feFuncG", "feFuncB", "feFuncA"]
                .iter()
                .position(|f| *f == name)
            else {
                continue;
            };
            self.spend(self.weight_of(c))?;
            let kind = self.attr(c, "type").unwrap_or_default();
            let number = |name: &str, or: f64| -> Result<f32, Stop> {
                Ok(self.numbers(c, name, [or])?[0] as f32)
            };
            let table = || -> Vec<f32> {
                let stated = self.attr(c, "tableValues").unwrap_or_default();
                parse_numbers(&stated).iter().map(|v| *v as f32).collect()
            };
            out[channel] = match kind.trim() {
                "identity" => TransferFunction::Identity,
                "table" => TransferFunction::Table(table()),
                "discrete" => TransferFunction::Discrete(table()),
                "linear" => TransferFunction::Linear {
                    slope: number("slope", 1.0)?,
                    intercept: number("intercept", 0.0)?,
                },
                "gamma" => TransferFunction::Gamma {
                    amplitude: number("amplitude", 1.0)?,
                    exponent: number("exponent", 1.0)?,
                    offset: number("offset", 0.0)?,
                },
                other => return Err(not_applied(format!("{name} type `{other}` is not read"))),
            };
        }
        Ok(out)
    }

    fn convolve(&self, idx: usize, units: &Units) -> Result<Convolve, Stop> {
        let whole = |v: f64| (v.fract() == 0.0 && v >= 0.0).then_some(v as u32);
        let order = self.pair(idx, "order", 3.0)?;
        let [Some(cols), Some(rows)] = order.map(whole) else {
            return Err(not_applied("order is not two whole numbers"));
        };
        let stated = self.attr(idx, "kernelMatrix").unwrap_or_default();
        let kernel: Vec<f32> = parse_numbers(&stated).iter().map(|v| *v as f32).collect();
        let sum: f32 = kernel.iter().sum();
        let [divisor] = self.numbers(
            idx,
            "divisor",
            [if sum == 0.0 { 1.0 } else { f64::from(sum) }],
        )?;
        let [bias] = self.numbers(idx, "bias", [0.0])?;
        let mut target = [cols / 2, rows / 2];
        for (t, name) in target.iter_mut().zip(["targetX", "targetY"]) {
            let [v] = self.numbers(idx, name, [f64::from(*t)])?;
            *t = whole(v).ok_or_else(|| not_applied(format!("{name} is not a whole number")))?;
        }
        // One canvas pixel where no kernel unit is stated.
        let unit = match self.attr(idx, "kernelUnitLength") {
            None => [1.0; 2],
            Some(_) => units.lengths(self.pair(idx, "kernelUnitLength", 1.0)?),
        };
        Ok(Convolve {
            order: [cols, rows],
            kernel,
            divisor: divisor as f32,
            bias: bias as f32,
            target,
            edge: self.keyword(idx, "edgeMode", &EDGES, EdgeMode::Duplicate)?,
            preserve_alpha: self.keyword(
                idx,
                "preserveAlpha",
                &[("true", true), ("false", false)],
                false,
            )?,
            unit,
        })
    }

    fn lighting(&mut self, idx: usize, units: &Units, specular: bool) -> Result<Lighting, Stop> {
        let [surface] = self.numbers(idx, "surfaceScale", [1.0])?;
        let model = if specular {
            let [constant] = self.numbers(idx, "specularConstant", [1.0])?;
            let [exponent] = self.numbers(idx, "specularExponent", [1.0])?;
            Reflection::Specular {
                constant: constant as f32,
                exponent: exponent as f32,
            }
        } else {
            let [constant] = self.numbers(idx, "diffuseConstant", [1.0])?;
            Reflection::Diffuse {
                constant: constant as f32,
            }
        };
        let colour = self.filter_colour(idx, "lighting-color", None, [1.0; 3])?;
        let source = self.children_of(idx).into_iter().find(|c| {
            matches!(
                self.name_of(*c),
                "feDistantLight" | "fePointLight" | "feSpotLight"
            )
        });
        let Some(source) = source else {
            return Err(not_applied("the lighting has no light source"));
        };
        self.spend(self.weight_of(source))?;
        let one =
            |name: &str, or: f64| -> Result<f64, Stop> { Ok(self.numbers(source, name, [or])?[0]) };
        let at = |names: [&str; 3]| -> Result<[f32; 3], Stop> {
            Ok(units.point([
                one(names[0], 0.0)?,
                one(names[1], 0.0)?,
                one(names[2], 0.0)?,
            ]))
        };
        let light = match self.name_of(source) {
            "feDistantLight" => Light::Distant {
                azimuth: one("azimuth", 0.0)? as f32,
                elevation: one("elevation", 0.0)? as f32,
            },
            "fePointLight" => Light::Point {
                at: at(["x", "y", "z"])?,
            },
            _ => Light::Spot {
                at: at(["x", "y", "z"])?,
                to: at(["pointsAtX", "pointsAtY", "pointsAtZ"])?,
                exponent: one("specularExponent", 1.0)? as f32,
                cone: match self.attr(source, "limitingConeAngle") {
                    Some(_) => Some(one("limitingConeAngle", 0.0)? as f32),
                    None => None,
                },
            },
        };
        Ok(Lighting {
            surface_scale: units.depth(surface),
            unit: match self.attr(idx, "kernelUnitLength") {
                None => [1.0; 2],
                Some(_) => units.lengths(self.pair(idx, "kernelUnitLength", 1.0)?),
            },
            colour: [colour[0], colour[1], colour[2]],
            light,
            model,
        })
    }

    /// `feImage`'s picture on the canvas, fitted in the subregion `area`.
    fn filter_image(&mut self, idx: usize, aff: Aff, area: BBox) -> Result<Uid, Stop> {
        let href = self.attr(idx, "href").unwrap_or_default();
        if href.trim().starts_with('#') {
            return Err(not_applied("feImage of an element is not imported"));
        }
        let (bytes, (iw, ih)) = data_png(&href).map_err(not_applied)?;
        if iw == 0 || ih == 0 || area.w() <= 0.0 || area.h() <= 0.0 {
            let path = self.next_path();
            return Ok(blank(self.canvas, &path, &mut self.b));
        }
        let how = self.attr(idx, "preserveAspectRatio").unwrap_or_default();
        let from = [0.0, 0.0, f64::from(iw), f64::from(ih)];
        let whole = aff.then(fit(
            from,
            [area.lo[0], area.lo[1], area.w(), area.h()],
            &how,
        ));
        let offset = whole.apply([0.0, 0.0]);
        if ![offset[0], offset[1], whole.a, whole.d]
            .iter()
            .all(|v| (*v as f32).is_finite())
        {
            return Err(not_applied("feImage lies past the f32 range"));
        }
        let layer = DocumentLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            blend: Blend::NORMAL,
            mask: None,
            transform: LayerTransform {
                offset: offset.map(|v| v as f32),
                scale: [whole.a as f32, whole.d as f32],
                ..identity_transform()
            },
            styles: Vec::new(),
            liquify: Vec::new(),
            kind: DocumentLayerKind::Image {
                source: RasterRef::PngBytes(bytes),
                resampler: self.resampler,
            },
        };
        Ok(self.emit(&layer, None)?)
    }
}
