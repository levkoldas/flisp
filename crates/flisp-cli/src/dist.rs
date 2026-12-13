use crate::pipeline::source_files;
use std::fs;
use std::path::{Path, PathBuf};

pub(super) fn run(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: flisp dist <new-directory> --stdlib <dir>";
    let mut destination: Option<&str> = None;
    let mut stdlib: Option<&str> = None;
    let mut i = 0usize;
    let mut positional_only = false;
    while i < args.len() {
        let a = args[i].as_str();
        if !positional_only && a == "--" {
            positional_only = true;
            i += 1;
            continue;
        }
        if !positional_only && a == "--stdlib" {
            if stdlib.is_some() {
                return Err("duplicate flag `--stdlib`".into());
            }
            let Some(val) = args.get(i + 1).map(String::as_str) else {
                return Err(USAGE.into());
            };
            if val.is_empty() || val.starts_with('-') {
                return Err(USAGE.into());
            }
            stdlib = Some(val);
            i += 2;
            continue;
        }
        if !positional_only && a.starts_with('-') {
            return Err(USAGE.into());
        }
        if destination.is_some() || a.is_empty() {
            return Err(USAGE.into());
        }
        destination = Some(a);
        i += 1;
    }
    let (Some(destination), Some(stdlib)) = (destination, stdlib) else {
        return Err(USAGE.into());
    };
    let destination = Path::new(destination);
    let stdlib = Path::new(stdlib);
    let files = source_files(stdlib, "stdlib")?;

    // Claim a new directory before populating it. Never clean up a path we couldn't create.
    fs::create_dir(destination)
        .map_err(|e| format!("create distribution directory `{}`: {e}", destination.display()))?;
    if let Err(error) = populate(destination, stdlib, files) {
        return Err(match fs::remove_dir_all(destination) {
            Ok(()) => error,
            Err(cleanup) => format!("{error}; remove incomplete distribution `{}`: {cleanup}", destination.display()),
        });
    }
    println!("distributed Flisp to `{}`", destination.display());
    Ok(())
}

fn populate(destination: &Path, stdlib: &Path, files: Vec<PathBuf>) -> Result<(), String> {
    let executable = std::env::current_exe().map_err(|e| format!("locate Flisp executable: {e}"))?;
    copy(&executable, &destination.join(format!("flisp{}", std::env::consts::EXE_SUFFIX)))?;
    copy_library_sources(stdlib, &destination.join("stdlib"), &files)
}

fn copy_library_sources(source: &Path, destination: &Path, files: &[PathBuf]) -> Result<(), String> {
    for relative in files {
        let target = destination.join(relative);
        let parent = target.parent().expect("stdlib file has a parent");
        fs::create_dir_all(parent)
            .map_err(|e| format!("create stdlib directory `{}`: {e}", parent.display()))?;
        copy(&source.join(relative), &target)?;
    }
    Ok(())
}

fn copy(source: &Path, target: &Path) -> Result<(), String> {
    fs::copy(source, target).map(|_| ()).map_err(|e| {
        format!("copy `{}` to `{}`: {e}", source.display(), target.display())
    })
}
