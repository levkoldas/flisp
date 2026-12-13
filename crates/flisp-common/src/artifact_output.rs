use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct StagedArtifact<'a> {
    destination: &'a Path,
    temporary: Option<PathBuf>,
}

impl<'a> StagedArtifact<'a> {
    pub fn write(destination: &'a Path, bytes: &[u8], executable: bool) -> Result<Self, String> {
        match fs::symlink_metadata(destination) {
            Ok(meta) if !meta.is_file() => return Err(format!("output `{}` is not a regular file", destination.display())),
            Err(error) if error.kind() != io::ErrorKind::NotFound => {
                return Err(format!("inspect output `{}`: {error}", destination.display()));
            }
            _ => {}
        }
        // A sibling file ensures the final rename stays on the same filesystem.
        // https://pubs.opengroup.org/onlinepubs/9799919799.2024edition/functions/rename.html
        let parent = destination.parent().ok_or_else(|| format!("invalid output path `{}`", destination.display()))?;
        let basename = destination.file_name().ok_or_else(|| format!("invalid output path `{}`", destination.display()))?.to_string_lossy();
        let (temporary, mut file) = loop {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!(".flisp-{}-{id}.tmp", std::process::id());
            if basename.trim_end_matches(['.', ' ']).eq_ignore_ascii_case(&name) { continue; }
            let path = parent.join(name);
            match OpenOptions::new().create_new(true).write(true).open(&path) {
                Ok(file) => break (path, file),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(format!("stage output `{}`: {error}", destination.display())),
            }
        };
        let staged = Self { destination, temporary: Some(temporary) };
        let result = file.write_all(bytes).and_then(|()| if executable { make_executable(&file) } else { Ok(()) });
        drop(file);
        result.map_err(|error| format!("write output `{}`: {error}", destination.display()))?;
        Ok(staged)
    }

    pub fn publish(mut self) -> Result<(), String> {
        fs::rename(self.temporary.as_ref().unwrap(), self.destination)
            .map_err(|error| format!("publish output `{}`: {error}", self.destination.display()))?;
        self.temporary = None;
        Ok(())
    }
}

impl Drop for StagedArtifact<'_> {
    fn drop(&mut self) {
        if let Some(path) = self.temporary.take() {
            let _ = fs::remove_file(path);
        }
    }
}

pub fn make_executable(file: &File) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = file.metadata()?.permissions();
        let mode = permissions.mode();
        permissions.set_mode(mode | ((mode & 0o444) >> 2));
        file.set_permissions(permissions)?;
    }
    #[cfg(not(unix))]
    let _ = file;
    Ok(())
}
