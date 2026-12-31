//! `libraw` of a build without the `raw` feature. No file is ever opened
//! ([`super::open`] refuses first), so a [`Handle`] has no value.

use std::convert::Infallible;
use std::marker::PhantomData;

pub(crate) use super::libraw_types::*;
use crate::libraw_sys as sys;

pub(crate) struct Handle<'a> {
    never: Infallible,
    _data: PhantomData<&'a [u8]>,
}

impl<'a> Handle<'a> {
    pub fn open(_: &'a [u8], _: u32) -> Result<Handle<'a>, Error> {
        Err(Error {
            code: FILE_UNSUPPORTED,
            message: "this build was made without the `raw` feature".into(),
        })
    }

    pub fn info(&self) -> Result<sys::PixlRawInfo, Error> {
        match self.never {}
    }

    pub fn black_pattern(&self) -> Result<Vec<u32>, Error> {
        match self.never {}
    }

    pub fn unpack(&mut self, _: crate::cancel::Cancel) -> Result<(), Error> {
        match self.never {}
    }

    pub fn mosaic(&self) -> Result<Mosaic<'_>, Error> {
        match self.never {}
    }

    pub fn exif(&self) -> Vec<ExifEntry<'_>> {
        match self.never {}
    }

    pub fn thumbs(&self, _: u32) -> Vec<ThumbInfo> {
        match self.never {}
    }

    pub fn thumb(&mut self, _: u32) -> Result<Thumb, Error> {
        match self.never {}
    }
}
