//! Pass 114: a `Sink::Path` is written whole or not at all.
//!
//! The bytes go to a temp file beside the target, are flushed, and replace
//! it by a rename (`src/atomic_write.rs`). These tests hold what a caller
//! sees: the bytes are what `Sink::Bytes` returns, no temp is left after a
//! success or a failure, a failure leaves an old file whole, and what
//! `std::fs::write` did with links, permissions and read-only files is kept.
//! The failure between the flushed temp and the rename is the module's own
//! unit test. A missing fixture fails the test, it never skips.

use pixl_engine::graph::lower::convert::Written;
use pixl_engine::*;
use std::fs;
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

/// A fresh directory of this test's own under the system temp directory.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "pixl-atomic-write-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn request(sink: Sink) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(fixture("test222.png")),
        sink,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 4,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance: None,
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: None,
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

fn to(path: &Path) -> Sink {
    Sink::Path(path.to_string_lossy().into_owned())
}

fn written_bytes(written: Written) -> Vec<u8> {
    match written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

/// The bytes on disk are the bytes `Sink::Bytes` returns, over no file and
/// over an existing one, and only the target is left in the directory.
#[test]
fn a_path_holds_exactly_the_bytes_and_no_temp_is_left() {
    let want = written_bytes(convert(request(Sink::Bytes)).unwrap().written);
    let dir = scratch("bytes");
    let target = dir.join("out.png");
    let report = convert(request(to(&target))).unwrap();
    match report.written {
        Written::File { path, bytes } => {
            assert_eq!(path, target.to_string_lossy());
            assert_eq!(bytes, want.len() as u64);
        }
        Written::Bytes(_) => panic!("expected Sink::Path"),
    }
    assert_eq!(fs::read(&target).unwrap(), want);
    assert_eq!(listing(&dir), vec!["out.png".to_string()]);

    // Over an existing, longer file: replaced whole, nothing of it left.
    fs::write(&target, vec![7u8; want.len() + 4096]).unwrap();
    convert(request(to(&target))).unwrap();
    assert_eq!(fs::read(&target).unwrap(), want);
    assert_eq!(listing(&dir), vec!["out.png".to_string()]);
    fs::remove_dir_all(&dir).unwrap();
}

/// A refused request never opens the target: an old file keeps its bytes,
/// and no temp is made. (The encode runs before any file is opened, so a
/// refusal at any stage leaves the same state.)
#[test]
fn a_refused_request_leaves_the_old_file_whole() {
    let dir = scratch("refused");
    let target = dir.join("out.jpg");
    fs::write(&target, b"the old file").unwrap();
    let mut r = request(to(&target));
    r.encode = Encode::Jpeg {
        quality: 0,
        subsampling: Subsampling::Yuv422,
        optimize: false,
        gain_map: None,
    };
    let e = convert(r).unwrap_err();
    assert!(
        matches!(&e, PixlError::InvalidRequest { field, .. } if field == "encode.quality"),
        "{e:?}"
    );
    assert_eq!(fs::read(&target).unwrap(), b"the old file");
    assert_eq!(listing(&dir), vec!["out.jpg".to_string()]);
    fs::remove_dir_all(&dir).unwrap();
}

/// A directory that doesn't exist: an `Io` error naming the path, nothing
/// made. A path that is a directory: the same, the directory untouched.
#[test]
fn a_missing_directory_or_a_directory_is_an_io_error_naming_the_path() {
    let dir = scratch("missing");
    let target = dir.join("no-such-dir").join("out.png");
    let e = convert(request(to(&target))).unwrap_err();
    assert!(
        matches!(&e, PixlError::Io { path, .. } if path == &target.to_string_lossy()),
        "{e:?}"
    );
    assert_eq!(listing(&dir), Vec::<String>::new());

    let sub = dir.join("a-dir");
    fs::create_dir(&sub).unwrap();
    let e = convert(request(to(&sub))).unwrap_err();
    assert!(
        matches!(&e, PixlError::Io { path, .. } if path == &sub.to_string_lossy()),
        "{e:?}"
    );
    assert_eq!(listing(&dir), vec!["a-dir".to_string()]);
    assert_eq!(listing(&sub), Vec::<String>::new());
    fs::remove_dir_all(&dir).unwrap();
}

/// A read-only file is refused, untouched, as `fs::write` refuses it; the
/// check is PIXL's own, so it holds under root too (the container).
#[test]
fn a_read_only_file_is_refused_untouched() {
    let dir = scratch("readonly");
    let target = dir.join("out.png");
    fs::write(&target, b"keep me").unwrap();
    let mut p = fs::metadata(&target).unwrap().permissions();
    p.set_readonly(true);
    fs::set_permissions(&target, p).unwrap();
    let e = convert(request(to(&target))).unwrap_err();
    assert!(
        matches!(&e, PixlError::Io { path, detail } if path == &target.to_string_lossy() && detail.contains("read-only")),
        "{e:?}"
    );
    assert_eq!(fs::read(&target).unwrap(), b"keep me");
    assert_eq!(listing(&dir), vec!["out.png".to_string()]);
    let mut p = fs::metadata(&target).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    p.set_readonly(false);
    fs::set_permissions(&target, p).unwrap();
    fs::remove_dir_all(&dir).unwrap();
}

/// A symbolic link is written through, as `fs::write` does: the link stays
/// a link and its target holds the new bytes. An existing file's mode is
/// carried onto the new one.
#[cfg(unix)]
#[test]
fn a_link_is_written_through_and_the_mode_is_carried() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let want = written_bytes(convert(request(Sink::Bytes)).unwrap().written);
    let dir = scratch("link");
    let real = dir.join("real.png");
    fs::write(&real, b"old").unwrap();
    fs::set_permissions(&real, fs::Permissions::from_mode(0o640)).unwrap();
    let link = dir.join("link.png");
    symlink(&real, &link).unwrap();

    convert(request(to(&link))).unwrap();
    assert!(
        fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read(&real).unwrap(), want);
    assert_eq!(
        fs::metadata(&real).unwrap().permissions().mode() & 0o777,
        0o640
    );
    assert_eq!(
        listing(&dir),
        vec!["link.png".to_string(), "real.png".to_string()]
    );
    fs::remove_dir_all(&dir).unwrap();
}
