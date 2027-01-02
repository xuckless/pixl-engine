//! Optional content (ISO 32000-2 §8.11): which groups the caller has on, and
//! whether a membership dictionary or a visibility expression shows.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::pdf::crypt::PDF_DOC_HIGH;
use crate::pdf::{Dict, Object, PdfFile};

/// The most groups one file's are read for.
const MAX_GROUPS: usize = 65_536;
/// The deepest visibility expression.
const MAX_DEPTH: usize = 32;
/// The most groups and expressions one membership dictionary looks at.
const MAX_TERMS: usize = 4096;

/// Which optional content groups (layers) are on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PdfLayers {
    /// As the file's default configuration states (`/OCProperties /D`).
    FileDefault,
    /// These groups, by the `id` [`super::PdfImportReport::layers`] gives
    /// each; every other is off. An id that names no group is refused by
    /// `layers`.
    On(Vec<u32>),
}

/// One optional content group of a file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PdfLayer {
    /// The group's object number.
    pub id: u32,
    /// Its `/Name`.
    pub name: String,
    /// Whether it was on for this import.
    pub on: bool,
}

/// A PDF text string (§7.9.2.2): UTF-16BE or UTF-8 after its mark, else
/// PDFDocEncoding.
pub(super) fn text_string(s: &[u8]) -> String {
    if let Some(rest) = s.strip_prefix(&[0xFE, 0xFF]) {
        let units = rest.as_chunks::<2>().0.iter();
        return char::decode_utf16(units.map(|p| u16::from_be_bytes(*p)))
            .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
            .collect();
    }
    if let Some(rest) = s.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(rest).into_owned();
    }
    s.iter()
        .map(|&b| match b {
            0x80..=0x9E => PDF_DOC_HIGH[usize::from(b - 0x80)],
            0xA0 => '\u{20ac}',
            _ => char::from(b),
        })
        .collect()
}

fn bad(msg: impl Into<String>) -> PixlError {
    PixlError::invalid("source", format!("PDF optional content: {}", msg.into()))
}

/// A name or an array of names, as a list.
fn names(o: Option<Object>) -> Vec<String> {
    match o {
        Some(Object::Name(n)) => vec![n],
        Some(Object::Array(a)) => a
            .iter()
            .filter_map(|o| o.name().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// What the file's optional content comes to for one import.
#[derive(Default)]
pub(super) struct Layers {
    /// Each group by object number: on or off, or `None` when its intent
    /// gives it no say.
    groups: HashMap<u32, Option<bool>>,
    /// Membership dictionaries already worked out.
    shown: HashMap<u32, bool>,
}

impl Layers {
    /// The groups of the catalog `root`, switched as `stated`, and their list.
    pub(super) fn read(
        file: &mut PdfFile,
        root: &Dict,
        stated: &PdfLayers,
        skipped: &mut Vec<String>,
    ) -> Result<(Layers, Vec<PdfLayer>), PixlError> {
        let props = match file.get_key(root, "OCProperties")? {
            Some(Object::Dict(d)) => d,
            _ => Dict::default(),
        };
        let config = match file.get_key(&props, "D")? {
            Some(Object::Dict(d)) => d,
            _ => Dict::default(),
        };
        let refs = |file: &mut PdfFile, d: &Dict, key: &str| -> Result<Vec<u32>, PixlError> {
            Ok(match file.get_key(d, key)? {
                Some(Object::Array(a)) => a
                    .iter()
                    .filter_map(super::object_number)
                    .take(MAX_GROUPS)
                    .collect(),
                _ => Vec::new(),
            })
        };
        let listed = refs(file, &props, "OCGs")?;
        let on: HashSet<u32> = match stated {
            PdfLayers::On(ids) => {
                let known: HashSet<u32> = listed.iter().copied().collect();
                if let Some(id) = ids.iter().find(|id| !known.contains(id)) {
                    return Err(PixlError::invalid(
                        "layers",
                        format!("{id} is not an optional content group of the file"),
                    ));
                }
                ids.iter().copied().collect()
            }
            PdfLayers::FileDefault => {
                if config.get("AS").is_some() {
                    skipped.push("the default layer configuration also switches groups by their usage (/AS), which is not applied".to_string());
                }
                let off_first = config.get("BaseState").and_then(Object::name) == Some("OFF");
                let mut on: HashSet<u32> = if off_first {
                    HashSet::new()
                } else {
                    listed.iter().copied().collect()
                };
                on.extend(refs(file, &config, "ON")?);
                for id in refs(file, &config, "OFF")? {
                    on.remove(&id);
                }
                on
            }
        };
        let mut wanted = names(file.get_key(&config, "Intent")?);
        if wanted.is_empty() {
            wanted.push("View".to_string());
        }
        let mut layers = Layers::default();
        let mut list = Vec::new();
        for id in listed {
            let Object::Dict(group) = file.get(id)? else {
                continue;
            };
            let name = match file.get_key(&group, "Name")? {
                Some(Object::Str(s)) => text_string(&s),
                _ => String::new(),
            };
            let mut intent = names(file.get_key(&group, "Intent")?);
            if intent.is_empty() {
                intent.push("View".to_string());
            }
            let has_say = wanted.iter().any(|w| w == "All" || intent.contains(w));
            let state = on.contains(&id);
            if !has_say && !state {
                skipped.push(format!(
                    "the layer `{name}` is off, but its intent {intent:?} is not the configuration's: it hides nothing"
                ));
            }
            if layers.groups.insert(id, has_say.then_some(state)).is_none() {
                list.push(PdfLayer {
                    id,
                    name,
                    on: state,
                });
            }
        }
        Ok((layers, list))
    }

    /// Whether what `oc` (a group, a membership dictionary, or a reference to
    /// one) marks is drawn.
    pub(super) fn shows(&mut self, file: &mut PdfFile, oc: &Object) -> Result<bool, PixlError> {
        let num = super::object_number(oc);
        if let Some(group) = num.and_then(|n| self.groups.get(&n)) {
            return Ok(group.unwrap_or(true));
        }
        if let Some(shown) = num.and_then(|n| self.shown.get(&n)) {
            return Ok(*shown);
        }
        let shown = self.membership(file, oc)?.unwrap_or(true);
        if let Some(n) = num {
            self.shown.insert(n, shown);
        }
        Ok(shown)
    }

    /// A membership dictionary (`OCMD`); `None` when nothing in it has a say.
    fn membership(&self, file: &mut PdfFile, oc: &Object) -> Result<Option<bool>, PixlError> {
        let Object::Dict(d) = file.resolve(oc)? else {
            return Ok(None);
        };
        if d.get("Type").and_then(Object::name) != Some("OCMD") {
            return Ok(None);
        }
        let mut terms = MAX_TERMS;
        if let Some(ve) = d.get("VE") {
            return self.expression(file, ve, 0, &mut terms);
        }
        // `/OCGs` is one group, or an array of them.
        let members = match d.get("OCGs") {
            None => Vec::new(),
            Some(o) if super::object_number(o).is_some_and(|n| self.groups.contains_key(&n)) => {
                vec![o.clone()]
            }
            Some(o) => match file.resolve(o)? {
                Object::Array(a) => a,
                _ => Vec::new(),
            },
        };
        let states: Vec<bool> = members
            .iter()
            .take(MAX_TERMS)
            .filter_map(super::object_number)
            .filter_map(|n| self.groups.get(&n).copied().flatten())
            .collect();
        // The state looked for, and whether every member must have it.
        let (want, every) = match d.get("P").map(Object::name) {
            None | Some(Some("AnyOn")) => (true, false),
            Some(Some("AllOn")) => (true, true),
            Some(Some("AnyOff")) => (false, false),
            Some(Some("AllOff")) => (false, true),
            Some(_) => return Err(bad("a membership dictionary's /P is none of the four")),
        };
        Ok((!states.is_empty()).then(|| {
            if every {
                states.iter().all(|s| *s == want)
            } else {
                states.contains(&want)
            }
        }))
    }

    /// A visibility expression: a group, or `[/And|/Or|/Not operands…]`.
    fn expression(
        &self,
        file: &mut PdfFile,
        o: &Object,
        depth: usize,
        terms: &mut usize,
    ) -> Result<Option<bool>, PixlError> {
        *terms = terms
            .checked_sub(1)
            .filter(|_| depth <= MAX_DEPTH)
            .ok_or_else(|| {
                bad("a visibility expression is deeper than 32 or longer than 4096 terms")
            })?;
        if let Some(group) = super::object_number(o).and_then(|n| self.groups.get(&n)) {
            return Ok(*group);
        }
        let Object::Array(a) = file.resolve(o)? else {
            return Ok(None);
        };
        let Some((op, operands)) = a.split_first() else {
            return Err(bad("an empty visibility expression"));
        };
        let mut values = Vec::new();
        for operand in operands {
            values.extend(self.expression(file, operand, depth + 1, terms)?);
        }
        let value = match op.name() {
            Some("And") => values.iter().all(|v| *v),
            Some("Or") => values.contains(&true),
            Some("Not") if operands.len() == 1 => !values.first().copied().unwrap_or(false),
            _ => {
                return Err(bad(
                    "a visibility expression is not /And, /Or, or /Not of one",
                ));
            }
        };
        Ok((!values.is_empty()).then_some(value))
    }
}
