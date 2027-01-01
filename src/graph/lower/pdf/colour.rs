//! PDF colour spaces and their way into linear PixlRGB. DeviceGray and
//! DeviceRGB are read as sRGB (stated in `docs/engine/import.md`); ICCBased
//! goes through its own profile; Lab is read relative to its white; CMYK goes through the caller's CMYK profile
//! or is refused or listed per [`DeviceCmyk`], never guessed.

use std::rc::Rc;
use std::sync::Arc;

use lcms2::Profile;

use crate::color::{ColourSpaceRef, cms};
use crate::error::PixlError;
use crate::pdf::function::{Budget, Function};
use crate::pdf::{Dict, Object, PdfFile};

/// The space of an ICCBased `profile` stating `n` components, or why it is
/// none: the profile must describe that many.
pub(super) fn icc_space(n: usize, profile: Vec<u8>) -> Cs {
    use lcms2::ColorSpaceSignature as Signature;
    let want = match n {
        1 => Signature::GrayData,
        3 => Signature::RgbData,
        4 => Signature::CmykData,
        other => return Cs::Unsupported(format!("an ICCBased space of {other} components")),
    };
    match Profile::new_icc(&profile) {
        Ok(p) if p.color_space() == want => Cs::Icc {
            n,
            profile: Arc::new(profile),
        },
        _ => Cs::Unsupported(format!(
            "an ICCBased space whose profile is not a readable one of {n} components"
        )),
    }
}

/// What a CMYK colour does when the file states no ICC profile for it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DeviceCmyk {
    /// The import is refused by `cmyk` at the first DeviceCMYK colour.
    Refuse,
    /// The paint is not drawn and is listed in `skipped`.
    ListInSkipped,
    /// The caller's CMYK output profile (ICC bytes) converts it
    /// (perceptual intent, black point compensation).
    Profile(Vec<u8>),
}

/// A colour space as the file states it.
#[derive(Debug)]
pub(super) enum Cs {
    Gray,
    Rgb,
    Cmyk,
    /// An ICC profile of `n` components (1, 3 or 4).
    Icc {
        n: usize,
        profile: Arc<Vec<u8>>,
    },
    Indexed {
        base: Rc<Cs>,
        hival: usize,
        table: Vec<u8>,
    },
    /// CIE L*a*b* (`0..=100`, then the ranges a* and b* are held to). Its
    /// colours are taken relative to its own white, which is white here too.
    Lab {
        range: [[f64; 2]; 2],
    },
    /// Separation or DeviceN: a tint transform into `alt`.
    Tint {
        alt: Rc<Cs>,
        function: Function,
    },
    /// A pattern, over the space an uncoloured one is inked in.
    Pattern(Option<Rc<Cs>>),
    Unsupported(String),
}

/// Why a colour could not be made.
#[derive(Debug)]
pub(super) enum Fail {
    /// The import stops, by the field the error names.
    Refuse(PixlError),
    /// The paint is not drawn; the sentence goes to `skipped`.
    Skip(String),
}

impl Cs {
    pub(super) fn components(&self) -> usize {
        match self {
            Cs::Gray | Cs::Indexed { .. } => 1,
            Cs::Tint { function, .. } => function.inputs(),
            Cs::Rgb | Cs::Lab { .. } => 3,
            Cs::Cmyk => 4,
            Cs::Icc { n, .. } => *n,
            Cs::Pattern(_) | Cs::Unsupported(_) => 0,
        }
    }

    /// The colour the space starts with (§8.6.5: black / full tint).
    pub(super) fn initial(&self) -> Vec<f64> {
        match self {
            Cs::Cmyk => vec![0.0, 0.0, 0.0, 1.0],
            Cs::Icc { n: 4, .. } => vec![0.0, 0.0, 0.0, 1.0],
            Cs::Tint { .. } => vec![1.0; self.components()],
            Cs::Gray
            | Cs::Rgb
            | Cs::Icc { .. }
            | Cs::Indexed { .. }
            | Cs::Lab { .. }
            | Cs::Pattern(_)
            | Cs::Unsupported(_) => vec![0.0; self.components()],
        }
    }

    /// What component `i`'s samples of `bits` bits stand for when an image
    /// states no `/Decode`.
    pub(super) fn decode(&self, i: usize, bits: usize) -> [f64; 2] {
        match self {
            Cs::Indexed { .. } => [0.0, ((1u32 << bits) - 1).into()],
            Cs::Lab { .. } if i == 0 => [0.0, 100.0],
            Cs::Lab { range } => range[(i - 1).min(1)],
            Cs::Gray
            | Cs::Rgb
            | Cs::Cmyk
            | Cs::Icc { .. }
            | Cs::Tint { .. }
            | Cs::Pattern(_)
            | Cs::Unsupported(_) => [0.0, 1.0],
        }
    }
}

/// Read the colour space object `o` (a name or an array). `resources` is the
/// current `/ColorSpace` sub-dictionary for named spaces.
pub(super) fn parse(
    file: &mut PdfFile,
    o: &Object,
    resources: &Dict,
    depth: usize,
) -> Result<Rc<Cs>, PixlError> {
    let o = file.resolve(o)?;
    if depth > 4 {
        return Ok(Rc::new(Cs::Unsupported(
            "colour spaces nested deeper than 4".into(),
        )));
    }
    let named = |n: &str| match n {
        "DeviceGray" | "G" | "CalGray" => Some(Cs::Gray),
        "DeviceRGB" | "RGB" | "CalRGB" => Some(Cs::Rgb),
        "DeviceCMYK" | "CMYK" => Some(Cs::Cmyk),
        "Pattern" => Some(Cs::Pattern(None)),
        _ => None,
    };
    match &o {
        Object::Name(n) => {
            if let Some(cs) = named(n) {
                return Ok(Rc::new(cs));
            }
            match file.get_key(resources, n)? {
                Some(found) if found != o => parse(file, &found, resources, depth + 1),
                _ => Ok(Rc::new(Cs::Unsupported(format!(
                    "colour space `{n}` is not defined in the resources"
                )))),
            }
        }
        Object::Array(a) => {
            let family = match a.first().map(|f| file.resolve(f)).transpose()? {
                Some(Object::Name(n)) => n,
                _ => {
                    return Ok(Rc::new(Cs::Unsupported(
                        "a colour space array with no family".into(),
                    )));
                }
            };
            let arg = |file: &mut PdfFile, i: usize| -> Result<Option<Object>, PixlError> {
                a.get(i).map(|x| file.resolve(x)).transpose()
            };
            match family.as_str() {
                "DeviceGray" | "CalGray" | "G" => Ok(Rc::new(Cs::Gray)),
                "DeviceRGB" | "CalRGB" | "RGB" => Ok(Rc::new(Cs::Rgb)),
                "DeviceCMYK" | "CMYK" => Ok(Rc::new(Cs::Cmyk)),
                "ICCBased" => {
                    let Some(Object::Stream(s)) = arg(file, 1)? else {
                        return Ok(Rc::new(Cs::Unsupported(
                            "an ICCBased space with no profile stream".into(),
                        )));
                    };
                    let n = file
                        .get_key(&s.dict, "N")?
                        .and_then(|o| o.int())
                        .unwrap_or(0);
                    let profile = file.stream_bytes(&s)?;
                    let n = usize::try_from(n).unwrap_or(0);
                    Ok(Rc::new(icc_space(n, profile)))
                }
                "Indexed" | "I" => {
                    let base = match arg(file, 1)? {
                        Some(b) => parse(file, &b, resources, depth + 1)?,
                        None => {
                            return Ok(Rc::new(Cs::Unsupported(
                                "an Indexed space with no base".into(),
                            )));
                        }
                    };
                    let hival = arg(file, 2)?
                        .and_then(|o| o.int())
                        .filter(|h| (0..=255).contains(h))
                        .unwrap_or(-1);
                    let table = match arg(file, 3)? {
                        Some(Object::Str(s)) => s,
                        Some(Object::Stream(s)) => file.stream_bytes(&s)?,
                        _ => Vec::new(),
                    };
                    if hival < 0
                        || base.components() == 0
                        || table.len() < (hival as usize + 1) * base.components()
                    {
                        return Ok(Rc::new(Cs::Unsupported(
                            "an Indexed space with a bad hival or a short table".into(),
                        )));
                    }
                    Ok(Rc::new(Cs::Indexed {
                        base,
                        hival: hival as usize,
                        table,
                    }))
                }
                "Separation" | "DeviceN" => {
                    let names = match arg(file, 1)? {
                        Some(Object::Array(n)) => n.len(),
                        _ => 1,
                    };
                    let alt = match arg(file, 2)? {
                        Some(b) => parse(file, &b, resources, depth + 1)?,
                        None => {
                            return Ok(Rc::new(Cs::Unsupported(
                                "a tint space with no alternate".into(),
                            )));
                        }
                    };
                    let function = match a.get(3) {
                        Some(f) => Function::parse(file, f, &mut Budget::default())?,
                        None => {
                            return Ok(Rc::new(Cs::Unsupported(
                                "a tint space with no transform".into(),
                            )));
                        }
                    };
                    if function.inputs() != names {
                        return Ok(Rc::new(Cs::Unsupported(
                            "a tint space whose transform takes other colorants".into(),
                        )));
                    }
                    if let Some(why) = function.unsupported() {
                        return Ok(Rc::new(Cs::Unsupported(format!(
                            "a tint transform that is {why}"
                        ))));
                    }
                    Ok(Rc::new(Cs::Tint { alt, function }))
                }
                "Lab" => {
                    let range = match arg(file, 1)? {
                        Some(Object::Dict(d)) => match d.get("Range") {
                            Some(r) => file.numbers(r)?,
                            None => Vec::new(),
                        },
                        _ => Vec::new(),
                    };
                    Ok(Rc::new(Cs::Lab {
                        range: match range[..] {
                            [a, b, c, d] => [[a, b], [c, d]],
                            _ => [[-100.0, 100.0]; 2],
                        },
                    }))
                }
                "Pattern" => Ok(Rc::new(Cs::Pattern(match arg(file, 1)? {
                    Some(b) => Some(parse(file, &b, resources, depth + 1)?),
                    None => None,
                }))),
                other => Ok(Rc::new(Cs::Unsupported(format!(
                    "the {other} colour space"
                )))),
            }
        }
        _ => Ok(Rc::new(Cs::Unsupported(
            "a colour space that is neither a name nor an array".into(),
        ))),
    }
}

/// How colours are converted: the caller's CMYK policy, and the thread count.
pub(super) struct Converter<'a> {
    pub cmyk: &'a DeviceCmyk,
    pub threads: usize,
}

fn lin(space: &ColourSpaceRef, ch: u8, src: &[f32], threads: usize) -> Result<Vec<f32>, Fail> {
    let from = cms::profile_for(space).map_err(Fail::Refuse)?;
    let to = cms::linear_working(false).map_err(Fail::Refuse)?;
    cms::move_f32(src, ch, &from, 3, &to, threads).map_err(Fail::Refuse)
}

/// DeviceCMYK / CMYK-ICC samples (each `0..=1`) into linear PixlRGB through
/// a CMYK profile.
fn cmyk_to_linear(profile: &[u8], src: &[f32], threads: usize) -> Result<Vec<f32>, Fail> {
    let from = Profile::new_icc(profile).map_err(|e| {
        Fail::Skip(format!(
            "a CMYK profile that Little CMS cannot read ({e:?})"
        ))
    })?;
    crate::print::inks_to_linear(src, &from, threads)
        .map_err(|e| Fail::Skip(format!("a CMYK profile that cannot be used ({e})")))
}

impl Converter<'_> {
    /// `comps` in `cs` as linear PixlRGB.
    pub(super) fn linear(&self, cs: &Cs, comps: &[f64]) -> Result<[f32; 3], Fail> {
        let one = self.linear_many(cs, comps, 1)?;
        Ok([one[0], one[1], one[2]])
    }

    /// `n` colours (`comps` holds `n` runs of the space's components) as
    /// interleaved linear PixlRGB.
    pub(super) fn linear_many(&self, cs: &Cs, comps: &[f64], n: usize) -> Result<Vec<f32>, Fail> {
        let k = cs.components();
        let plain = !matches!(cs, Cs::Pattern(_) | Cs::Unsupported(_));
        if plain && (k == 0 || comps.len() != n * k) {
            return Err(Fail::Skip(format!(
                "{n} colours of {} numbers in a space of {k} components",
                comps.len()
            )));
        }
        let c: Vec<f32> = comps.iter().map(|v| v.clamp(0.0, 1.0) as f32).collect();
        let t = self.threads;
        match cs {
            Cs::Gray => {
                let rgb: Vec<f32> = c.iter().flat_map(|g| [*g, *g, *g]).collect();
                lin(&ColourSpaceRef::Srgb, 3, &rgb, t)
            }
            Cs::Rgb => lin(&ColourSpaceRef::Srgb, 3, &c, t),
            Cs::Icc {
                n: n @ (1 | 3),
                profile,
            } => lin(&ColourSpaceRef::Icc(profile.to_vec()), *n as u8, &c, t),
            Cs::Icc { profile, .. } => cmyk_to_linear(profile, &c, t),
            Cs::Cmyk => match self.cmyk {
                DeviceCmyk::Refuse => Err(Fail::Refuse(PixlError::invalid(
                    "cmyk",
                    "the file paints in DeviceCMYK and no CMYK profile is stated: PIXL will not guess the press's inks; state DeviceCmyk::Profile, or ListInSkipped to leave those paints out",
                ))),
                DeviceCmyk::ListInSkipped => Err(Fail::Skip(
                    "a DeviceCMYK paint (no CMYK profile stated, DeviceCmyk::ListInSkipped)".into(),
                )),
                DeviceCmyk::Profile(bytes) => cmyk_to_linear(bytes, &c, t),
            },
            Cs::Indexed { base, hival, table } => {
                let k = base.components();
                let mut base_comps = Vec::with_capacity(c.len() * k);
                for idx in comps {
                    let i = (idx.round().max(0.0) as usize).min(*hival);
                    // The table's bytes span each component's own range.
                    base_comps.extend(table[i * k..(i + 1) * k].iter().enumerate().map(
                        |(c, b)| {
                            let [lo, hi] = base.decode(c, 8);
                            lo + f64::from(*b) / 255.0 * (hi - lo)
                        },
                    ));
                }
                self.linear_many(base, &base_comps, n)
            }
            Cs::Tint { alt, function } => {
                let mut alt_comps = Vec::new();
                for t in comps.chunks_exact(function.inputs()) {
                    alt_comps.extend(function.eval(t));
                }
                if alt_comps.len() != n * alt.components() {
                    return Err(Fail::Skip(
                        "a tint transform that does not make its alternate's components".into(),
                    ));
                }
                self.linear_many(alt, &alt_comps, n)
            }
            Cs::Lab { range } => {
                let on = |v: f64, r: [f64; 2]| v.max(r[0]).min(r[1]);
                let lab: Vec<f64> = comps
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|c| {
                        [
                            c[0].clamp(0.0, 100.0),
                            on(c[1], range[0]),
                            on(c[2], range[1]),
                        ]
                    })
                    .collect();
                crate::print::lab_to_linear(&lab).map_err(Fail::Refuse)
            }
            Cs::Pattern(_) => Err(Fail::Skip(
                "a pattern colour space used as a plain colour".into(),
            )),
            Cs::Unsupported(why) => Err(Fail::Skip(format!("a colour in {why}"))),
        }
    }
}
