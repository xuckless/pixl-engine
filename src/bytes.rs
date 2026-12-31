//! The one byte cursor the parsers share: sequential reads that never run
//! past the end. Each parser keeps its own error type and field names; only
//! the bounds-checked cursor arithmetic lives here.

/// A cursor over a byte slice; every read that would pass the end returns
/// `None` and leaves the cursor where it was.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Cursor { data, at: 0 }
    }

    pub(crate) fn at(&self, at: usize) -> Self {
        Cursor {
            data: self.data,
            at: at.min(self.data.len()),
        }
    }

    pub(crate) fn pos(&self) -> usize {
        self.at
    }

    pub(crate) fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.at)
    }

    pub(crate) fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        let bytes = self.data.get(self.at..end)?;
        self.at = end;
        Some(bytes)
    }

    pub(crate) fn take_array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let bytes = self.take(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        Some(out)
    }

    pub(crate) fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    pub(crate) fn u32_le(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take_array()?))
    }

    pub(crate) fn u64_le(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take_array()?))
    }

    pub(crate) fn f32_le(&mut self) -> Option<f32> {
        Some(f32::from_le_bytes(self.take_array()?))
    }
}
