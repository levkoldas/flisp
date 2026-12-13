use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("flisp-dist-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create {}: {e}", path.display()),
            }
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(executable: impl AsRef<Path>, cwd: &Path) -> Command {
    let mut command = Command::new(executable.as_ref());
    command.current_dir(cwd).env_remove("FLISP_PATH");
    command
}

fn flisp(cwd: &Path) -> Command {
    cli(env!("CARGO_BIN_EXE_flisp"), cwd)
}

fn shipped_stdlib() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

fn failure(output: Output, diagnostic: &str) {
    assert!(!output.status.success(), "expected failure: {output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(diagnostic), "{stderr}");
}

#[test]
fn dist_rejects_invalid_requests_without_writing_or_overwriting() {
    let temp = TempDir::new();
    let root = &temp.0;
    for args in [
        &["dist", "new", "--stdlib"][..],
        &["dist", "new", "--stdlib", "--unknown"],
        &["dist", "new", "--unknown", "missing"],
        &["dist", "new", "--stdlib", "missing", "extra"],
    ] {
        failure(flisp(root).args(args).output().unwrap(), "usage: flisp dist");
        assert!(!root.join("new").exists());
    }
    failure(flisp(root).args(["dist", "new", "--stdlib", "missing"]).output().unwrap(), "read stdlib directory");
    assert!(!root.join("new").exists());

    fs::create_dir(root.join("existing")).unwrap();
    fs::write(root.join("existing/keep"), b"preexisting").unwrap();
    failure(flisp(root).args(["dist", "existing", "--stdlib"]).arg(shipped_stdlib()).output().unwrap(),
        "create distribution directory");
    assert_eq!(fs::read(root.join("existing/keep")).unwrap(), b"preexisting");
    assert_eq!(fs::read_dir(root.join("existing")).unwrap().count(), 1);
}

#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
mod native {
    use super::*;
    use std::io::Read;

    fn success(output: Output) -> Output {
        assert!(output.status.success(), "{output:?}");
        output
    }

    fn assert_same_file(left: &Path, right: &Path) {
        let mut first = fs::File::open(left).unwrap();
        let mut second = fs::File::open(right).unwrap();
        let mut remaining = first.metadata().unwrap().len();
        assert_eq!(remaining, second.metadata().unwrap().len(), "{left:?} vs {right:?}");
        let mut a = [0; 16384];
        let mut b = [0; 16384];
        while remaining > 0 {
            let n = remaining.min(a.len() as u64) as usize;
            first.read_exact(&mut a[..n]).unwrap();
            second.read_exact(&mut b[..n]).unwrap();
            assert!(a[..n] == b[..n], "{left:?} differs from {right:?}");
            remaining -= n as u64;
        }
    }

    fn assert_same_tree(left: &Path, right: &Path) {
        let entries = |dir: &Path| {
            let mut names: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name()).collect();
            names.sort_unstable();
            names
        };
        let names = entries(left);
        assert_eq!(names, entries(right));
        for name in names {
            let a = left.join(&name);
            let b = right.join(name);
            if a.is_dir() {
                assert_same_tree(&a, &b);
            } else {
                assert_same_file(&a, &b);
            }
        }
    }

    #[test]
    fn relocated_distributions_run_and_rebuild_identically() {
        let temp = TempDir::new();
        let root = &temp.0;
        let stdlib = shipped_stdlib();
        let work = root.join("work");
        fs::create_dir(&work).unwrap();
        // Installed stdlib wins over a workspace's implicit fallback.
        fs::create_dir(root.join("stdlib")).unwrap();
        fs::write(root.join("stdlib/fmt.fl"), b"(").unwrap();
        fs::write(work.join("program.fl"), r#"
            (module program
              (import std::fmt (u64->hex))
              (defn main () Unit (println (u64->hex 42u64))))
        "#).unwrap();

        let executable_name = format!("flisp{}", std::env::consts::EXE_SUFFIX);
        let mut artifacts = Vec::new();
        for (initial, relocated) in [("install-a", "relocated a"), ("install-b", "relocated b")] {
            success(flisp(root).args(["dist", initial, "--stdlib"]).arg(&stdlib).output().unwrap());
            let relocated = root.join(relocated);
            fs::rename(root.join(initial), &relocated).unwrap();
            let executable = relocated.join(&executable_name);
            assert_same_file(Path::new(env!("CARGO_BIN_EXE_flisp")), &executable);
            assert_same_tree(&stdlib, &relocated.join("stdlib"));
            assert_eq!(fs::read_dir(&relocated).unwrap().count(), 2);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let source_mode = fs::metadata(env!("CARGO_BIN_EXE_flisp")).unwrap().permissions().mode();
                assert_eq!(fs::metadata(&executable).unwrap().permissions().mode(), source_mode);
            }

            // std::fmt imports std::vec and std::protocol; neither is imported by the entry.
            let run = success(cli(&executable, &work).args(["run", "program.fl"]).output().unwrap());
            assert_eq!(run.stdout, b"0x2a\n");
            let artifact = relocated.join(format!("program{}", std::env::consts::EXE_SUFFIX));
            success(cli(&executable, &work).args(["bundle", "program.fl", "-o"]).arg(&artifact).output().unwrap());
            artifacts.push(artifact);
        }
        assert_same_file(&artifacts[0], &artifacts[1]);
        fs::remove_file(work.join("program.fl")).unwrap();
        let run = success(cli(&artifacts[0], &work).output().unwrap());
        assert_eq!(run.stdout, b"0x2a\n");
    }
}
