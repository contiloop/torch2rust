// SPDX-License-Identifier: BSD-3-Clause

//! Files that replace another one only when they are complete. This file has no original: PyTorch
//! writes over the old file, and a failure leaves neither the old nor the new one.
//!
//! [`open`] is for the other direction.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use torch2rust_c10::{Error, Result};

/// Opens a file for reading. The error names the file, as in Python.
pub fn open(path: &Path) -> Result<File> {
    File::open(path).map_err(|error| {
        let message = format!("{error}: '{}'", path.display());
        Error::from(error).with_message(message)
    })
}

/// A file that is written under another name in the same folder and gets its own name in
/// [`AtomicFile::commit`]. Until then, and after any error, the old file is as it was.
///
/// What PyTorch does with the target stays the same where it can: a symbolic link stays a link, and
/// the file that it points to is replaced. The new file has the permissions of the old one, and a file
/// that the user may not write to is an error. Other names of the old file (hard links) keep the old
/// contents.
///
/// If the program is killed while it writes, a file `.torch2rust-*.tmp` is left.
#[derive(Debug)]
pub struct AtomicFile {
    /// `None` after `commit`.
    file: Option<BufWriter<File>>,
    temporary: PathBuf,
    target: PathBuf,
    permissions: Option<Permissions>,
}

impl AtomicFile {
    pub fn create(path: &Path) -> io::Result<AtomicFile> {
        let target = follow_links(path)?;
        let permissions = match fs::metadata(&target) {
            Ok(old) if old.is_file() => {
                // Fails if the user may not write to the file, and changes nothing.
                OpenOptions::new().write(true).open(&target)?;
                Some(old.permissions())
            }
            Ok(old) if old.is_dir() => return Err(ErrorKind::IsADirectory.into()),
            Ok(_) => {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    "only a regular file can be replaced",
                ));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        let folder = folder_of(&target);
        loop {
            let temporary = folder.join(temporary_name());
            match OpenOptions::new().write(true).create_new(true).open(&temporary) {
                Ok(file) => {
                    let file = Some(BufWriter::new(file));
                    return Ok(AtomicFile { file, temporary, target, permissions });
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }

    /// Makes sure that the file is on the disk and gives it its name.
    pub fn commit(mut self) -> io::Result<()> {
        self.file().flush()?;
        let permissions = self.permissions.take();
        let file = self.file().get_ref();
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)?;
        }
        // Otherwise the new name could reach the disk before the contents do, and a power failure in
        // between would leave an empty file.
        file.sync_all()?;
        fs::rename(&self.temporary, &self.target)?;
        self.file = None;
        Ok(())
    }

    fn file(&mut self) -> &mut BufWriter<File> {
        self.file.as_mut().expect("only commit takes the file, and it takes self")
    }
}

impl Write for AtomicFile {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.file().write(data)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file().flush()
    }
}

impl Drop for AtomicFile {
    fn drop(&mut self) {
        if self.file.is_some() {
            // Nobody can be told about a failure here, and the first error is the one that counts.
            let _ = fs::remove_file(&self.temporary);
        }
    }
}

/// The folder that has the file, also for a name without a folder.
pub fn folder_of(path: &Path) -> &Path {
    path.parent().filter(|folder| !folder.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// The file that a symbolic link stands for, which need not exist.
fn follow_links(path: &Path) -> io::Result<PathBuf> {
    /// As many as Linux follows.
    const MOST: usize = 40;
    let mut path = path.to_owned();
    for _ in 0..MOST {
        match fs::read_link(&path) {
            // A relative link counts from its own folder, and `join` keeps an absolute one.
            Ok(target) => path = folder_of(&path).join(target),
            // No link, or no file at all. Whatever else is wrong shows when the file is created.
            Err(_) => return Ok(path),
        }
    }
    Err(io::Error::other("too many levels of symbolic links"))
}

/// A name that no other thread and hardly another program uses.
fn temporary_name() -> OsString {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let number = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(".torch2rust-{}-{number}.tmp", std::process::id()).into()
}
