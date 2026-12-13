#![cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]

use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::PathBuf;
use std::process::Command;

struct SourceFile(PathBuf);

impl SourceFile {
    fn create(source: &str) -> Self {
        for id in 0.. {
            let path = std::env::temp_dir().join(format!("flisp-allocation-{}-{id}.fl", std::process::id()));
            match File::create_new(&path) {
                Ok(mut file) => {
                    let source_file = Self(path);
                    file.write_all(source.as_bytes()).unwrap();
                    return source_file;
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("create {}: {err}", path.display()),
            }
        }
        unreachable!()
    }
}

impl Drop for SourceFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn profiled_native_allocations_distinguish_two_sites_of_the_same_type() {
    let source = SourceFile::create(concat!(
        "(defn main () I64\n",
        "  (let* ((a (cell 19))\n",
        "         (b (cell 23)))\n",
        "    (+ (cell-get a) (cell-get b))))\n",
    ));
    let output = Command::new(env!("CARGO_BIN_EXE_flisp"))
        .arg("run")
        .arg(&source.0)
        .args(["--stress-gc", "--profile-alloc"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.lines().next(), Some("42"));
    let bytes = |line| {
        let prefix = format!("[profile] site={}:{line}:13 type=(Cell I64) allocs=1 bytes=", source.0.display());
        stdout.lines().find_map(|row| row.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("missing allocation at line {line}:\n{stdout}"))
            .parse::<u64>()
            .unwrap()
    };
    let first = bytes(2);
    assert!(first > 0);
    assert_eq!(bytes(3), first);
}
