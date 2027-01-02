//! Photoshop's descriptor, the typed key and value tree its layer effects and
//! fill layers are written in (Adobe Photoshop File Formats Specification,
//! "Descriptor structure"). Every read is bounded by the block, and the
//! nesting by [`MAX_DEPTH`]; a value of a kind not read here is refused.

use super::psd::{Reader, err};
use crate::error::PixlError;

/// The deepest objects and lists may nest.
const MAX_DEPTH: usize = 16;

/// One value.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Value {
    Object(Descriptor),
    List(Vec<Value>),
    /// A double, an integer or a unit float (its unit is not kept).
    Number(f64),
    Text(String),
    /// An enumeration's value.
    Enum(String),
    Bool(bool),
    /// A class, an alias or raw data: read past.
    Other,
}

/// A class and its named values, in file order.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Descriptor {
    pub class: String,
    pub items: Vec<(String, Value)>,
}

impl Descriptor {
    pub(super) fn get(&self, key: &str) -> Option<&Value> {
        self.items.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub(super) fn number(&self, key: &str) -> Option<f64> {
        match self.get(key) {
            Some(Value::Number(n)) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    pub(super) fn object(&self, key: &str) -> Option<&Descriptor> {
        match self.get(key) {
            Some(Value::Object(d)) => Some(d),
            _ => None,
        }
    }

    pub(super) fn list(&self, key: &str) -> Option<&[Value]> {
        match self.get(key) {
            Some(Value::List(l)) => Some(l),
            _ => None,
        }
    }

    pub(super) fn word(&self, key: &str) -> Option<&str> {
        match self.get(key) {
            Some(Value::Enum(w) | Value::Text(w)) => Some(w),
            _ => None,
        }
    }

    pub(super) fn flag(&self, key: &str) -> Option<bool> {
        match self.get(key) {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        }
    }
}

/// A count and that many UTF-16BE code units, a trailing NUL dropped.
pub(super) fn unicode(r: &mut Reader<'_>) -> Result<String, PixlError> {
    let n = r.u32("a text length")? as usize;
    let bytes = r.bytes(n.saturating_mul(2), "a text")?;
    let units: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_be_bytes)
        .collect();
    Ok(String::from_utf16_lossy(&units)
        .trim_end_matches('\0')
        .to_string())
}

/// A key or class id: a length, or 0 for a four-character code.
fn id(r: &mut Reader<'_>) -> Result<String, PixlError> {
    let n = r.u32("an id length")? as usize;
    let bytes = r.bytes(if n == 0 { 4 } else { n }, "an id")?;
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

fn double(r: &mut Reader<'_>) -> Result<f64, PixlError> {
    let b = r.bytes(8, "a number")?;
    let mut word = [0; 8];
    word.copy_from_slice(b);
    Ok(f64::from_be_bytes(word))
}

/// The descriptor at the reader.
pub(super) fn descriptor(r: &mut Reader<'_>, depth: usize) -> Result<Descriptor, PixlError> {
    if depth > MAX_DEPTH {
        return Err(err(format!("a descriptor nests past {MAX_DEPTH} levels")));
    }
    unicode(r)?;
    let class = id(r)?;
    let count = r.u32("a descriptor's item count")?;
    let mut items = Vec::new();
    for _ in 0..count {
        let key = id(r)?;
        items.push((key, value(r, depth + 1)?));
    }
    Ok(Descriptor { class, items })
}

fn value(r: &mut Reader<'_>, depth: usize) -> Result<Value, PixlError> {
    if depth > MAX_DEPTH {
        return Err(err(format!("a descriptor nests past {MAX_DEPTH} levels")));
    }
    let kind = r.bytes(4, "a value's type")?;
    Ok(match kind {
        b"Objc" | b"GlbO" => Value::Object(descriptor(r, depth)?),
        b"VlLs" => {
            let n = r.u32("a list's length")?;
            let mut list = Vec::new();
            for _ in 0..n {
                list.push(value(r, depth + 1)?);
            }
            Value::List(list)
        }
        b"doub" => Value::Number(double(r)?),
        b"UntF" => {
            r.skip(4, "a unit")?;
            Value::Number(double(r)?)
        }
        b"long" => Value::Number(f64::from(r.u32("an integer")? as i32)),
        b"comp" => {
            r.skip(8, "a large integer")?;
            Value::Other
        }
        b"bool" => Value::Bool(r.u8("a boolean")? != 0),
        b"TEXT" => Value::Text(unicode(r)?),
        b"enum" => {
            id(r)?;
            Value::Enum(id(r)?)
        }
        b"type" | b"GlbC" | b"Clss" => {
            unicode(r)?;
            id(r)?;
            Value::Other
        }
        b"alis" | b"tdta" | b"Pth " => {
            let n = r.u32("a value's length")? as usize;
            r.skip(n, "a value")?;
            Value::Other
        }
        b"UnFl" => {
            r.skip(4, "a unit")?;
            let n = r.u32("a number count")? as usize;
            r.skip(n.saturating_mul(8), "numbers")?;
            Value::Other
        }
        other => {
            return Err(err(format!(
                "a descriptor value of type {:?} is not read",
                String::from_utf8_lossy(other)
            )));
        }
    })
}
