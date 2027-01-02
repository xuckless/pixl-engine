//! A value's name for the caches: everything it serialises, fed to a hash as
//! it stands, with no text between. Numbers go in by their bits (`-0.0` is not
//! `0.0`, one NaN is not another). Every value starts with its tag, a string
//! or a byte run says its length, a list ends with its own tag, and field and
//! variant names go in in the order written: two values that differ in any of
//! it are two streams of bytes. Names live in memory only; none is stored.

use std::borrow::Cow;
use std::cell::Cell;

use serde::ser::{self, Serialize};
use sha2::{Digest, Sha256};

/// Each string value fed, with the field, variant or map key it stands under.
pub(crate) type Names = Vec<(Option<String>, String)>;

/// What follows in the stream.
#[derive(Clone, Copy)]
enum Tag {
    Absent,
    Present,
    Bool,
    I64,
    U64,
    I128,
    U128,
    F32,
    F64,
    Str,
    Bytes,
    Seq,
    Map,
    UnitVariant,
    Variant,
    End,
}

/// The bytes fed to the hash at once: a payload is thousands of small values.
const FED: usize = 4096;

thread_local! {
    static NAMING: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread is feeding a name, and not writing text: a
/// [`super::Kept`] value is then its own name alone.
pub(crate) fn naming() -> bool {
    NAMING.get()
}

/// Feed `value` to `hash`; its strings, as [`crate::graph::RenderCache`] reads
/// them: a key stands until the next string value takes it.
pub(crate) fn feed<T: Serialize + ?Sized>(
    hash: &mut Sha256,
    value: &T,
) -> serde_json::Result<Names> {
    let mut namer = Namer {
        hash,
        fed: Vec::with_capacity(FED),
        names: Vec::new(),
        key: None,
        at_key: false,
    };
    let outer = NAMING.replace(true);
    let fed = value.serialize(&mut namer);
    NAMING.set(outer);
    fed?;
    namer.hash.update(&namer.fed);
    Ok(namer.names)
}

struct Namer<'h> {
    hash: &'h mut Sha256,
    /// What is yet to go to `hash`.
    fed: Vec<u8>,
    names: Names,
    /// Copied to a `String` only where a string value takes it.
    key: Option<Cow<'static, str>>,
    /// Whether what is being fed is a map's key.
    at_key: bool,
}

impl Namer<'_> {
    fn add(&mut self, bytes: &[u8]) {
        if self.fed.len() + bytes.len() > FED {
            self.hash.update(&self.fed);
            self.fed.clear();
        }
        if bytes.len() > FED {
            self.hash.update(bytes);
        } else {
            self.fed.extend_from_slice(bytes);
        }
    }

    fn put(&mut self, tag: Tag, bytes: &[u8]) {
        self.add(&[tag as u8]);
        self.add(bytes);
    }

    fn sized(&mut self, tag: Tag, bytes: &[u8]) {
        self.put(tag, &(bytes.len() as u64).to_le_bytes());
        self.add(bytes);
    }

    /// A field's or a variant's name, before what stands under it.
    fn under(&mut self, name: &'static str) {
        self.sized(Tag::Str, name.as_bytes());
        self.key = Some(Cow::Borrowed(name));
    }
}

impl ser::Serializer for &mut Namer<'_> {
    type Ok = ();
    type Error = serde_json::Error;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    fn serialize_bool(self, v: bool) -> serde_json::Result<()> {
        self.put(Tag::Bool, &[u8::from(v)]);
        Ok(())
    }

    fn serialize_i8(self, v: i8) -> serde_json::Result<()> {
        self.serialize_i64(v.into())
    }

    fn serialize_i16(self, v: i16) -> serde_json::Result<()> {
        self.serialize_i64(v.into())
    }

    fn serialize_i32(self, v: i32) -> serde_json::Result<()> {
        self.serialize_i64(v.into())
    }

    fn serialize_i64(self, v: i64) -> serde_json::Result<()> {
        self.put(Tag::I64, &v.to_le_bytes());
        Ok(())
    }

    fn serialize_i128(self, v: i128) -> serde_json::Result<()> {
        self.put(Tag::I128, &v.to_le_bytes());
        Ok(())
    }

    fn serialize_u8(self, v: u8) -> serde_json::Result<()> {
        self.serialize_u64(v.into())
    }

    fn serialize_u16(self, v: u16) -> serde_json::Result<()> {
        self.serialize_u64(v.into())
    }

    fn serialize_u32(self, v: u32) -> serde_json::Result<()> {
        self.serialize_u64(v.into())
    }

    fn serialize_u64(self, v: u64) -> serde_json::Result<()> {
        self.put(Tag::U64, &v.to_le_bytes());
        Ok(())
    }

    fn serialize_u128(self, v: u128) -> serde_json::Result<()> {
        self.put(Tag::U128, &v.to_le_bytes());
        Ok(())
    }

    fn serialize_f32(self, v: f32) -> serde_json::Result<()> {
        self.put(Tag::F32, &v.to_bits().to_le_bytes());
        Ok(())
    }

    fn serialize_f64(self, v: f64) -> serde_json::Result<()> {
        self.put(Tag::F64, &v.to_bits().to_le_bytes());
        Ok(())
    }

    fn serialize_char(self, v: char) -> serde_json::Result<()> {
        self.serialize_str(v.encode_utf8(&mut [0; 4]))
    }

    fn serialize_str(self, v: &str) -> serde_json::Result<()> {
        self.sized(Tag::Str, v.as_bytes());
        if self.at_key {
            self.key = Some(Cow::Owned(v.to_owned()));
        } else {
            let key = self.key.take().map(Cow::into_owned);
            self.names.push((key, v.to_owned()));
        }
        Ok(())
    }

    fn serialize_bytes(self, v: &[u8]) -> serde_json::Result<()> {
        self.sized(Tag::Bytes, v);
        Ok(())
    }

    fn serialize_none(self) -> serde_json::Result<()> {
        self.put(Tag::Absent, &[]);
        Ok(())
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> serde_json::Result<()> {
        self.put(Tag::Present, &[]);
        value.serialize(self)
    }

    fn serialize_unit(self) -> serde_json::Result<()> {
        self.serialize_none()
    }

    fn serialize_unit_struct(self, _: &'static str) -> serde_json::Result<()> {
        self.serialize_none()
    }

    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
    ) -> serde_json::Result<()> {
        self.put(Tag::UnitVariant, &[]);
        self.serialize_str(variant)
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        value: &T,
    ) -> serde_json::Result<()> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        value: &T,
    ) -> serde_json::Result<()> {
        self.put(Tag::Variant, &[]);
        self.under(variant);
        value.serialize(self)
    }

    fn serialize_seq(self, _: Option<usize>) -> serde_json::Result<Self> {
        self.put(Tag::Seq, &[]);
        Ok(self)
    }

    fn serialize_tuple(self, _: usize) -> serde_json::Result<Self> {
        self.serialize_seq(None)
    }

    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> serde_json::Result<Self> {
        self.serialize_seq(None)
    }

    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> serde_json::Result<Self> {
        self.put(Tag::Variant, &[]);
        self.under(variant);
        self.serialize_seq(None)
    }

    fn serialize_map(self, _: Option<usize>) -> serde_json::Result<Self> {
        self.put(Tag::Map, &[]);
        Ok(self)
    }

    fn serialize_struct(self, _: &'static str, _: usize) -> serde_json::Result<Self> {
        self.serialize_map(None)
    }

    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> serde_json::Result<Self> {
        self.put(Tag::Variant, &[]);
        self.under(variant);
        self.serialize_map(None)
    }
}

/// The compounds whose parts are values alone.
macro_rules! listed {
    ($($of:ident $part:ident),*) => {$(
        impl ser::$of for &mut Namer<'_> {
            type Ok = ();
            type Error = serde_json::Error;

            fn $part<T: Serialize + ?Sized>(&mut self, value: &T) -> serde_json::Result<()> {
                value.serialize(&mut **self)
            }

            fn end(self) -> serde_json::Result<()> {
                self.put(Tag::End, &[]);
                Ok(())
            }
        }
    )*};
}

/// The compounds whose parts are named.
macro_rules! fielded {
    ($($of:ident),*) => {$(
        impl ser::$of for &mut Namer<'_> {
            type Ok = ();
            type Error = serde_json::Error;

            fn serialize_field<T: Serialize + ?Sized>(
                &mut self,
                name: &'static str,
                value: &T,
            ) -> serde_json::Result<()> {
                self.under(name);
                value.serialize(&mut **self)
            }

            fn end(self) -> serde_json::Result<()> {
                self.put(Tag::End, &[]);
                Ok(())
            }
        }
    )*};
}

listed!(
    SerializeSeq serialize_element,
    SerializeTuple serialize_element,
    SerializeTupleStruct serialize_field,
    SerializeTupleVariant serialize_field
);
fielded!(SerializeStruct, SerializeStructVariant);

impl ser::SerializeMap for &mut Namer<'_> {
    type Ok = ();
    type Error = serde_json::Error;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> serde_json::Result<()> {
        self.at_key = true;
        let fed = key.serialize(&mut **self);
        self.at_key = false;
        fed
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> serde_json::Result<()> {
        value.serialize(&mut **self)
    }

    fn end(self) -> serde_json::Result<()> {
        self.put(Tag::End, &[]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::graph::NodeKind;
    use crate::graph::nodes::boxes::{Border, BoxShape, Boxes, Shadow};

    fn name<T: Serialize + ?Sized>(value: &T) -> [u8; 32] {
        let mut h = Sha256::new();
        feed(&mut h, value).expect("fed");
        h.finalize().into()
    }

    fn boxes() -> Boxes {
        Boxes {
            width: 64,
            height: 48,
            boxes: vec![BoxShape {
                rect: [1.0, 2.0, 3.0, 4.0],
                radii: [0.0; 4],
                fill: Some([0.5, 0.5, 0.5, 1.0]),
                border: Some(Border {
                    widths: [1.0; 4],
                    colour: [0.0, 0.0, 0.0, 1.0],
                }),
                shadow: Some(Shadow {
                    offset: [0.0, 2.0],
                    sigma: 3.0,
                    spread: 0.0,
                    colour: [0.0, 0.0, 0.0, 0.5],
                }),
            }],
        }
    }

    /// Every field of a payload, its optional parts and its count, changes the
    /// name; an equal payload keeps it.
    #[test]
    fn a_changed_field_is_another_name() {
        let changes: [fn(&mut Boxes); 16] = [
            |b| b.width = 65,
            |b| b.height = 49,
            |b| {
                let first = b.boxes[0];
                b.boxes.push(first);
            },
            |b| b.boxes.clear(),
            |b| b.boxes[0].rect[3] = 5.0,
            |b| b.boxes[0].radii[0] = -0.0,
            |b| b.boxes[0].fill = None,
            |b| b.boxes[0].fill = Some([f32::NAN, 0.5, 0.5, 1.0]),
            |b| b.boxes[0].fill = Some([f32::INFINITY, 0.5, 0.5, 1.0]),
            |b| b.boxes[0].border = None,
            |b| b.boxes[0].border.iter_mut().for_each(|v| v.widths[1] = 2.0),
            |b| b.boxes[0].border.iter_mut().for_each(|v| v.colour[0] = 1.0),
            |b| b.boxes[0].shadow = None,
            |b| b.boxes[0].shadow.iter_mut().for_each(|v| v.offset[0] = 1.0),
            |b| b.boxes[0].shadow.iter_mut().for_each(|v| v.sigma = 4.0),
            |b| b.boxes[0].shadow.iter_mut().for_each(|v| v.spread = 1.0),
        ];
        let named = |b: Boxes| name(&NodeKind::Boxes(b));
        assert_eq!(named(boxes()), named(boxes()));
        let mut seen = vec![named(boxes())];
        for (k, change) in changes.iter().enumerate() {
            let mut b = boxes();
            change(&mut b);
            let new = named(b);
            assert!(!seen.contains(&new), "change {k}");
            seen.push(new);
        }
    }

    /// Where one part ends and the next begins is part of the name.
    #[test]
    fn parts_do_not_run_together() {
        assert_ne!(name(&["ab", "c"]), name(&["a", "bc"]));
        let lists = |a: &[u32], b: &[u32]| name(&vec![a.to_vec(), b.to_vec()]);
        assert_ne!(lists(&[1], &[]), lists(&[], &[1]));
        assert_ne!(name(&Some(None::<u32>)), name(&None::<Option<u32>>));
        assert_ne!(name(&json!({"a": 1})), name(&json!({"b": 1})));
        assert_ne!(name(&json!(1)), name(&json!(1.0)));
    }

    #[test]
    fn strings_are_read_with_their_keys() {
        let value = json!({"a": ["x", "y\"z"], "Path": "/p", "n": [1, 2]});
        let mut got = feed(&mut Sha256::new(), &value).expect("fed");
        got.sort_unstable();
        let mut want = [(Some("a"), "x"), (None, "y\"z"), (Some("Path"), "/p")]
            .map(|(k, s)| (k.map(str::to_owned), s.to_owned()));
        want.sort_unstable();
        assert_eq!(got, want);
    }
}
