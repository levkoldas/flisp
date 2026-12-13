use crate::artifact_cli::{Command as ArtifactCommand, Options};
use crate::pipeline::{CompileOptions, source_files};
use crate::workspace::Workspace;
use flisp_common::TargetTriple;
use flisp_opt::Optimization;
use std::fs;
use std::io;
use std::path::Path;
use std::process::{Command, Output};

pub(super) fn run_suite(args: &[String]) -> Result<(), String> {
    let flags = Options::parse(ArtifactCommand::Test, args)?;
    let input = Path::new(flags.inputs.first().copied().unwrap_or("stdlib"));
    let host = (std::env::consts::OS, std::env::consts::ARCH);
    match (flags.target, host) {
        (None, ("linux" | "windows", "x86_64") | ("linux", "aarch64"))
        | (Some(TargetTriple::LinuxX86_64), ("linux", "x86_64"))
        | (Some(TargetTriple::LinuxAarch64), ("linux", "aarch64"))
        | (Some(TargetTriple::WindowsX86_64), ("windows", "x86_64"))
        | (Some(TargetTriple::Wasm32), _) => {}
        (None, _) => return Err("hosted tests require x86-64 Linux/Windows or AArch64 Linux; select a standalone target with --target".into()),
        (Some(target), (os, arch)) => return Err(format!("cannot execute standalone target {target} on {arch}-{os}")),
    }
    let meta = input.metadata().map_err(|e| format!("read `{}`: {e}", input.display()))?;
    let sources = if meta.is_dir() {
        source_files(input, "test")?.into_iter().map(|path| input.join(path)).collect()
    } else if meta.is_file() && input.extension().is_some_and(|ext| ext == "fl") {
        vec![input.to_path_buf()]
    } else {
        return Err(format!("`{}` is not a Flisp source file or test directory", input.display()));
    };
    let driver = std::env::current_exe().map_err(|e| format!("locate Flisp executable: {e}"))?;
    let workspace = flags.target.map(|_| Workspace::temporary("test")).transpose()?;
    let options = flags.compile_options();
    let mut failed = 0;
    for (i, path) in sources.iter().enumerate() {
        let context = format!("test `{}`", path.display());
        let result = Expectation::load(path).and_then(|expectation| {
            if let Some(workspace) = &workspace {
                let image = workspace.path.join(format!("{i}.{}", crate::executable_extension(options.target)));
                let mut build = Command::new(&driver);
                build.args(["build", "--target", options.target.triple_str(), "-o"]).arg(&image);
                add_source_options(&mut build, options);
                build.arg("--").arg(path);
                let output = launch(&mut build, &context)?;
                match expectation {
                    Expectation::Diagnostic(expected) => {
                        check_rejection(&output, &context, &expected)?;
                        if image.try_exists().map_err(|e| format!("{context}: inspect `{}`: {e}", image.display()))? {
                            return Err(format!("{context}: rejected build wrote `{}`", image.display()));
                        }
                        Ok(())
                    }
                    Expectation::Run(expected) => {
                        if !output.status.success() {
                            return Err(process_error(&format!("{context}: build failed for {}", options.target), &output));
                        }
                        if options.target == TargetTriple::Wasm32 {
                            expected.run_wasm(&image, None, &context)
                        } else {
                            expected.run(&mut Command::new(&image), &context, true)
                        }
                    }
                }
            } else {
                let mut command = Command::new(&driver);
                match expectation {
                    Expectation::Diagnostic(expected) => {
                        command.arg("inspect");
                        add_source_options(&mut command, options);
                        command.arg("--").arg(path);
                        check_rejection(&launch(&mut command, &context)?, &context, &expected)
                    }
                    Expectation::Run(expected) => {
                        command.arg("run");
                        add_source_options(&mut command, options);
                        command.arg("--").arg(path);
                        expected.run(&mut command, &context, true)
                    }
                }
            }
        });
        match result {
            Ok(()) => println!("PASS {}", path.display()),
            Err(error) => {
                eprintln!("FAIL {error}");
                failed += 1;
            }
        }
    }
    println!("\ntest result: {} passed, {failed} failed", sources.len() - failed);
    if failed == 0 { Ok(()) } else { Err(format!("{failed} test file(s) failed")) }
}

fn add_source_options(command: &mut Command, options: CompileOptions<'_>) {
    if options.optimization == Optimization::None { command.arg("-O0"); }
    for path in options.search_paths { command.arg("-I").arg(path); }
}

pub(super) enum Expectation {
    Diagnostic(String),
    Run(RuntimeExpectation),
}

pub(super) struct RuntimeExpectation {
    exit: u8,
    stdout: Option<Vec<u8>>,
    stderr: Option<Vec<u8>>,
}

impl Expectation {
    pub(super) fn load(source: &Path) -> Result<Self, String> {
        fn optional_read(path: &Path) -> Result<Option<Vec<u8>>, String> {
            match fs::read(path) {
                Ok(bytes) => Ok(Some(bytes)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(format!("read conformance expectation `{}`: {e}", path.display())),
            }
        }
        let exit_path = source.with_extension("exit");
        let exit = optional_read(&exit_path)?;
        let stdout = optional_read(&source.with_extension("stdout"))?;
        let stderr = optional_read(&source.with_extension("stderr"))?;
        let diagnostic_path = source.with_extension("compile-error");
        if let Some(bytes) = optional_read(&diagnostic_path)? {
            if exit.is_some() || stdout.is_some() || stderr.is_some() {
                return Err(format!("`{}` cannot be combined with runtime expectations", diagnostic_path.display()));
            }
            let diagnostic = String::from_utf8(bytes).ok().filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("expected nonempty UTF-8 diagnostic in `{}`", diagnostic_path.display()))?;
            Ok(Self::Diagnostic(diagnostic))
        } else {
            let exit = match exit {
                Some(bytes) => std::str::from_utf8(&bytes).ok().and_then(|s| s.trim().parse().ok())
                    .ok_or_else(|| format!("expected an exit status from 0 to 255 in `{}`", exit_path.display()))?,
                None => 0,
            };
            Ok(Self::Run(RuntimeExpectation { exit, stdout, stderr }))
        }
    }
}

impl RuntimeExpectation {
    pub(super) fn run(&self, command: &mut Command, context: &str, stream: bool) -> Result<(), String> {
        if stream && self.stdout.is_none() && self.stderr.is_none() {
            let status = command.status().map_err(|e| launch_error(command, context, e))?;
            return if status.code() == Some(i32::from(self.exit)) { Ok(()) }
                else { Err(format!("{context}: expected exit {}, got {status}", self.exit)) };
        }
        let result = launch(command, context)?;
        if result.status.code() != Some(i32::from(self.exit)) {
            return Err(process_error(&format!("{context}: expected exit {}", self.exit), &result));
        }
        self.check_streams(&result, context)
    }

    pub(super) fn run_wasm(&self, image: &Path, cwd: Option<&Path>, context: &str) -> Result<(), String> {
        let result = launch_wasm(image, &image.with_extension("status"), context, |command| {
            if let Some(cwd) = cwd {
                command.current_dir(cwd).env_remove("FLISP_PATH");
            }
        })?;
        if result.status.code() != Some(i32::from(self.exit)) {
            return Err(process_error(&format!("{context}: expected exit {}", self.exit), &result));
        }
        self.check_streams(&result, context)
    }

    fn check_streams(&self, result: &Output, context: &str) -> Result<(), String> {
        for (stream, wanted, actual) in [("stdout", &self.stdout, &result.stdout), ("stderr", &self.stderr, &result.stderr)] {
            if let Some(wanted) = wanted && actual != wanted {
                return Err(format!("{context}: {stream} differs\nexpected: {:?}\nactual:   {:?}",
                    String::from_utf8_lossy(wanted), String::from_utf8_lossy(actual)));
            }
        }
        Ok(())
    }
}

pub(super) fn check_rejection(result: &Output, context: &str, expected: &str) -> Result<(), String> {
    // Match the compiler's diagnosed rejection, not an arbitrary failure,
    // signal, or successful process that happens to print the same text.
    // https://rustc-dev-guide.rust-lang.org/tests/ui.html
    let expected = expected.trim();
    if result.status.code() != Some(1) || !String::from_utf8_lossy(&result.stderr).contains(expected) {
        return Err(process_error(&format!("{context}: expected compilation failure with diagnostic {expected:?}"), result));
    }
    Ok(())
}

fn launch_error(command: &Command, context: &str, error: io::Error) -> String {
    format!("{context}: launch `{}`: {error}", command.get_program().to_string_lossy())
}

pub(super) fn launch(command: &mut Command, context: &str) -> Result<Output, String> {
    command.output().map_err(|e| launch_error(command, context, e))
}

pub(super) fn launch_wasm(
    image: &Path, status: &Path, context: &str, configure: impl FnOnce(&mut Command),
) -> Result<Output, String> {
    // An engine or loader failure cannot satisfy `.exit` or `.compile-error`.
    const RUNNER: &str = r#"
        const [image, status, ...args] = process.argv.slice(1);
        const code = runFlispWasm(image, args);
        require('node:fs').writeFileSync(status, Buffer.from([code]), { flag: 'wx' });
    "#;
    let mut command = crate::wasm_command(image, RUNNER)?;
    command.arg(status);
    configure(&mut command);
    let mut result = launch(&mut command, context)?;
    if !result.status.success() {
        return Err(process_error(&format!("{context}: WebAssembly host failed"), &result));
    }
    let bytes = fs::read(status).map_err(|e| format!("{context}: read WebAssembly result: {e}"))?;
    fs::remove_file(status).map_err(|e| format!("{context}: remove WebAssembly result: {e}"))?;
    let [code] = bytes.as_slice() else { return Err(format!("{context}: invalid WebAssembly result record")); };
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        result.status = std::process::ExitStatus::from_raw(i32::from(*code) << 8);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::ExitStatusExt;
        result.status = std::process::ExitStatus::from_raw(u32::from(*code));
    }
    Ok(result)
}

pub(super) fn process_error(context: &str, output: &Output) -> String {
    format!("{context}: {}\nstdout:\n{}\nstderr:\n{}", output.status,
        String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr))
}
