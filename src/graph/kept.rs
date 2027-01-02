//! One item of a long list a node holds (a shape of a thousand) with its name:
//! an edit of one names that one again, and copies none of the others.

use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Deserializer, Serialize, Serializer, ser};
use sha2::{Digest, Sha256};

use super::named;

/// A value shared by the clones of the list it stands in; it derefs to the
/// value, and `.into()` makes one. The one way to change it (a mutable deref)
/// copies a shared value and drops its name. Serialises, compares and prints as
/// the value.
pub struct Kept<T>(Arc<Held<T>>);

#[derive(Clone)]
struct Held<T> {
    value: T,
    name: OnceLock<[u8; 32]>,
}

impl<T: Serialize> Kept<T> {
    /// SHA-256 of the value as fed ([`named::feed`]), made on first use. The
    /// strings it holds are not listed: a value that names a resource is not
    /// kept this way.
    pub(crate) fn name(&self) -> serde_json::Result<[u8; 32]> {
        if let Some(name) = self.0.name.get() {
            return Ok(*name);
        }
        let mut h = Sha256::new();
        named::feed(&mut h, &self.0.value)?;
        Ok(*self.0.name.get_or_init(|| h.finalize().into()))
    }
}

impl<T> Clone for Kept<T> {
    fn clone(&self) -> Self {
        Kept(self.0.clone())
    }
}

impl<T> From<T> for Kept<T> {
    fn from(value: T) -> Self {
        Kept(Arc::new(Held {
            value,
            name: OnceLock::new(),
        }))
    }
}

impl<T> Deref for Kept<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0.value
    }
}

impl<T: Clone> DerefMut for Kept<T> {
    fn deref_mut(&mut self) -> &mut T {
        let held = Arc::make_mut(&mut self.0);
        held.name = OnceLock::new();
        &mut held.value
    }
}

impl<T: PartialEq> PartialEq for Kept<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0.value == other.0.value
    }
}

impl<T: fmt::Debug> fmt::Debug for Kept<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.value.fmt(f)
    }
}

impl<T: Serialize> Serialize for Kept<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if named::naming() {
            s.serialize_bytes(&self.name().map_err(ser::Error::custom)?)
        } else {
            self.0.value.serialize(s)
        }
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Kept<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        T::deserialize(d).map(Kept::from)
    }
}

#[cfg(feature = "schema")]
impl<T: schemars::JsonSchema> schemars::JsonSchema for Kept<T> {
    fn inline_schema() -> bool {
        T::inline_schema()
    }

    fn schema_name() -> std::borrow::Cow<'static, str> {
        T::schema_name()
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        T::schema_id()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        T::json_schema(generator)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A change drops the name, a clone keeps its own, and the text written is
    /// the value's.
    #[test]
    fn a_change_is_another_name_and_a_clone_keeps_its_own() {
        let mut a = Kept::from(vec![1.0f32, 2.0]);
        let first = a.name().expect("named");
        let b = a.clone();
        assert!(Arc::ptr_eq(&a.0, &b.0));
        a[1] = 3.0;
        assert_ne!(a.name().expect("named"), first);
        assert_eq!(b.name().expect("named"), first);
        assert_eq!(*b, [1.0, 2.0]);
        a[1] = 2.0;
        assert_eq!(a.name().expect("named"), first);
        assert_eq!(serde_json::to_string(&a).expect("json"), "[1.0,2.0]");
    }
}
