//! A caller's file is written whole or not at all (Pass 114).
//!
//! The bytes go to a temp file beside the target (same directory, so the
//! same filesystem), are flushed to the disk, and the temp is renamed over
//! the target. A process killed mid-write leaves the old file whole and at
//! most one stale `.<name>.pixl-<pid>-<n>.tmp` beside it, which the host may
//! sweep by that pattern (the engine keeps nothing between calls). Any error
//! after the temp exists removes it; nothing is retried.
//!
//! What `std::fs::write` did is kept where a caller could see it: a symbolic
//! link is written through (the link stays, its target is replaced), an
//! existing file's permissions are carried over, and a file that can't be
//! opened for writing (read-only, or held by another process on Windows) is
//! refused, untouched. A rename makes a new file, so ownership, extended
//! attributes, ACLs and the file's other hard links are not carried.
//!
//! On Windows `std::fs::rename` replaces an existing file (`MoveFileExW` or
//! `SetFileInformationByHandle`, per its documentation at Rust 1.95); a
//! target held open without `FILE_SHARE_DELETE` makes it fail, which is an
//! `Io` error naming the path, the temp removed.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::error::PixlError;

/// The temp names tried before giving up (another writer holds each).
const TEMP_TRIES: u32 = 16;

/// The longest file name the common filesystems take (ext4 and APFS: 255
/// bytes; NTFS: 255 UTF-16 units, never more than the bytes).
const NAME_MAX: usize = 255;

/// Write `bytes` to `path`, whole or not at all.
pub(crate) fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), PixlError> {
    write_atomic_with(path, bytes, |_| Ok(()))
}

/// [`write_atomic`] with a step between the flushed temp and the rename,
/// where the tests inject a failure.
fn write_atomic_with(
    path: &str,
    bytes: &[u8],
    before_rename: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<(), PixlError> {
    let target = resolve(path)?;
    let carried = match fs::metadata(&target) {
        Ok(m) if m.is_dir() => return Err(PixlError::io(path, "the path is a directory")),
        Ok(m) => {
            // As `fs::write` would: a file it couldn't open for writing is
            // refused, untouched. `readonly` is checked as well, so a
            // read-only file is refused even where the open would pass (root).
            if m.permissions().readonly() {
                return Err(PixlError::io(path, "the file is read-only"));
            }
            OpenOptions::new()
                .write(true)
                .open(&target)
                .map_err(|e| PixlError::io(path, e))?;
            Some(m.permissions())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(PixlError::io(path, e)),
    };
    let name = target
        .file_name()
        .ok_or_else(|| PixlError::io(path, "the path names no file"))?;
    let dir = match target.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let (temp, file) =
        create_temp(dir, name, carried.as_ref()).map_err(|e| PixlError::io(path, e))?;
    match fill(file, &temp, &target, bytes, carried, before_rename) {
        Ok(()) => Ok(()),
        Err(e) => match fs::remove_file(&temp) {
            Ok(()) => Err(PixlError::io(path, e)),
            Err(r) if r.kind() == io::ErrorKind::NotFound => Err(PixlError::io(path, e)),
            Err(r) => Err(PixlError::io(
                path,
                format!(
                    "{e}; and the temp file {} could not be removed: {r}",
                    temp.display()
                ),
            )),
        },
    }
}

/// The file the bytes replace: a symbolic link's final target, so the link
/// stays as `fs::write` leaves it.
fn resolve(path: &str) -> Result<PathBuf, PixlError> {
    let p = Path::new(path);
    match fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_symlink() => fs::canonicalize(p).map_err(|e| {
            PixlError::io(
                path,
                format!("a symbolic link whose target can't be resolved: {e}"),
            )
        }),
        _ => Ok(p.to_path_buf()),
    }
}

/// A new temp file beside the target, never one that exists. Over an
/// existing file it is created no more open than that file (`carried`), so
/// the bytes are never readable by more than the target's readers; [`fill`]
/// then sets the permissions exactly.
fn create_temp(
    dir: &Path,
    name: &OsStr,
    carried: Option<&Permissions>,
) -> io::Result<(PathBuf, File)> {
    let pid = std::process::id();
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if let Some(p) = carried {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(p.mode());
    }
    #[cfg(not(unix))]
    let _ = carried;
    let mut last = None;
    for n in 0..TEMP_TRIES {
        let suffix = format!(".pixl-{pid}-{n}.tmp");
        // A long target name is cut, so the temp's own name still fits.
        let room = NAME_MAX - 1 - suffix.len();
        let mut temp_name = OsString::from(".");
        if name.len() <= room {
            temp_name.push(name);
        } else {
            let long = name.to_string_lossy();
            let cut = (0..=room.min(long.len()))
                .rev()
                .find(|&i| long.is_char_boundary(i))
                .unwrap_or(0);
            temp_name.push(&long[..cut]);
        }
        temp_name.push(suffix);
        let temp = dir.join(temp_name);
        match options.open(&temp) {
            Ok(file) => return Ok((temp, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last.unwrap_or_else(|| io::Error::other("no temp name")))
}

/// The bytes into the temp, flushed to the disk, closed, then renamed over
/// the target.
fn fill(
    mut file: File,
    temp: &Path,
    target: &Path,
    bytes: &[u8],
    carried: Option<Permissions>,
    before_rename: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<()> {
    file.write_all(bytes)?;
    if let Some(permissions) = carried {
        file.set_permissions(permissions)?;
    }
    file.sync_all()?;
    // Closed before the rename: Windows refuses to rename an open file.
    drop(file);
    before_rename(temp)?;
    fs::rename(temp, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "pixl-atomic-{name}-{}-{}",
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

    /// A failure after the temp is whole and flushed, just before the
    /// rename: the old file keeps its bytes and no temp is left.
    #[test]
    fn a_failure_before_the_rename_leaves_the_old_file_whole_and_no_temp() {
        let dir = scratch("fail");
        let target = dir.join("out.png");
        fs::write(&target, b"the old file").unwrap();
        let mut seen = None;
        let e = write_atomic_with(target.to_str().unwrap(), b"new bytes", |temp| {
            assert_eq!(fs::read(temp).unwrap(), b"new bytes");
            seen = Some(temp.to_path_buf());
            Err(io::Error::other("injected"))
        })
        .unwrap_err();
        assert!(
            matches!(&e, PixlError::Io { path, detail } if path == target.to_str().unwrap() && detail.contains("injected")),
            "{e:?}"
        );
        let temp = seen.unwrap();
        let temp_name = temp.file_name().unwrap().to_string_lossy();
        assert!(
            temp_name.starts_with(".out.png.pixl-") && temp_name.ends_with(".tmp"),
            "{temp_name}"
        );
        assert_eq!(fs::read(&target).unwrap(), b"the old file");
        assert_eq!(listing(&dir), vec!["out.png".to_string()]);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A name at the filesystem's limit is still written.
    #[test]
    fn a_name_of_255_bytes_is_written() {
        let dir = scratch("long");
        // Multi-byte characters, so the cut has boundaries to respect.
        let name = "é€".repeat(51);
        assert_eq!(name.len(), 255);
        let target = dir.join(&name);
        write_atomic(target.to_str().unwrap(), b"mine").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"mine");
        assert_eq!(listing(&dir), vec![name]);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Over a private file the temp is private from its first byte.
    #[cfg(unix)]
    #[test]
    fn the_temp_is_no_more_open_than_the_target() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("mode");
        let private = Permissions::from_mode(0o600);
        let (temp, _file) = create_temp(&dir, OsStr::new("out.png"), Some(&private)).unwrap();
        let mode = fs::metadata(&temp).unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0, "{mode:o}");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A taken temp name moves to the next; the one it skipped is untouched.
    #[test]
    fn a_taken_temp_name_is_never_clobbered() {
        let dir = scratch("taken");
        let target = dir.join("out.png");
        let taken = dir.join(format!(".out.png.pixl-{}-0.tmp", std::process::id()));
        fs::write(&taken, b"someone else's").unwrap();
        write_atomic(target.to_str().unwrap(), b"mine").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"mine");
        assert_eq!(fs::read(&taken).unwrap(), b"someone else's");
        fs::remove_dir_all(&dir).unwrap();
    }
}
