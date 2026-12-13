use crate::pipeline::CompileOptions;
use flisp_common::TargetTriple;
use flisp_opt::Optimization;
use std::borrow::Cow;
use std::path::PathBuf;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Command { Build, Bundle, Compile, Link, Inspect, Test }

impl Command {
    fn name(self) -> &'static str {
        match self {
            Self::Build => "build", Self::Bundle => "bundle", Self::Compile => "compile",
            Self::Link => "link", Self::Inspect => "inspect", Self::Test => "test",
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Emit { Package, Llvm, Assembly }

pub(super) struct Options<'a> {
    pub inputs: Vec<&'a str>,
    output: Option<&'a str>,
    pub target: Option<TargetTriple>,
    pub debug: bool,
    pub emit: Emit,
    pub entry: Option<&'a str>,
    pub views: Vec<&'a str>,
    optimization: Optimization,
    opt_seen: bool,
    search_paths: Vec<PathBuf>,
}

impl<'a> Options<'a> {
    pub fn output_or(&self, default: impl FnOnce() -> String) -> Cow<'a, str> {
        self.output.map_or_else(|| Cow::Owned(default()), Cow::Borrowed)
    }

    pub fn output(&self) -> Option<&'a str> { self.output }

    // Consume an option and its operand together. A value can never be
    // reinterpreted as another option. https://pubs.opengroup.org/onlinepubs/9799919799.2024edition/basedefs/V1_chap12.html
    pub fn parse(command: Command, raw: &'a [String]) -> Result<Self, String> {
        let mut options = Self {
            inputs: Vec::new(), output: None, target: None, debug: false, emit: Emit::Package,
            entry: None, views: Vec::new(), optimization: Optimization::Full, opt_seen: false, search_paths: Vec::new(),
        };
        let mut emit_seen = false;
        let mut args = raw.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            if arg == "--" {
                options.inputs.extend(args);
                break;
            }
            if !arg.starts_with('-') {
                options.inputs.push(arg);
                continue;
            }
            let mut value = || args.next().filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or_else(|| format!("`{arg}` requires a value"));
            let repeated = || format!("`{arg}` may only be given once");
            match arg {
                "--target" if command != Command::Bundle => {
                    if options.target.is_some() { return Err(repeated()); }
                    let target = value()?;
                    options.target = Some(TargetTriple::parse(target).ok_or_else(|| format!("unknown target `{target}`"))?);
                }
                "-o" if !matches!(command, Command::Inspect | Command::Test) => {
                    if options.output.is_some() { return Err(repeated()); }
                    options.output = Some(value()?);
                }
                "-I" if command != Command::Link => options.search_paths.push(value()?.into()),
                "-O0" if command != Command::Link => {
                    if options.opt_seen { return Err("duplicate flag `-O0` / `-O2`".into()); }
                    options.optimization = Optimization::None;
                    options.opt_seen = true;
                }
                "-O2" if command != Command::Link => {
                    if options.opt_seen { return Err("duplicate flag `-O0` / `-O2`".into()); }
                    options.optimization = Optimization::Full;
                    options.opt_seen = true;
                }
                "-g" if matches!(command, Command::Build | Command::Compile) => {
                    if options.debug { return Err(repeated()); }
                    options.debug = true;
                }
                "--emit" if command == Command::Compile => {
                    if emit_seen { return Err(repeated()); }
                    emit_seen = true;
                    options.emit = match value()? {
                        "pkg" => Emit::Package, "llvm" => Emit::Llvm, "asm" => Emit::Assembly,
                        other => return Err(format!("unknown --emit mode `{other}` (use build for an executable)")),
                    };
    }
                "--entry" if command == Command::Link => {
                    if options.entry.is_some() { return Err(repeated()); }
                    options.entry = Some(value()?);
                }
                "--layouts" | "--effects" | "--calls" | "--ssa" | "--llvm" | "--asm" | "--roots"
                    if command == Command::Inspect => {
                        if options.views.contains(&arg) { return Err(repeated()); }
                        options.views.push(arg);
                    }
                _ => return Err(format!("unknown {} option `{arg}`", command.name())),
            }
        }
        match options.inputs.len() {
            0 if command == Command::Link => Err("link requires at least one package".into()),
            0 if command == Command::Test => Ok(options),
            0 => Err(format!("{} requires an input file", command.name())),
            1 => Ok(options),
            _ if command == Command::Link => Ok(options),
            _ => Err(format!("{} requires exactly one input file", command.name())),
        }
    }

    pub fn compile_options(&self) -> CompileOptions<'_> {
        CompileOptions {
            target: self.target.unwrap_or_else(TargetTriple::host),
            search_paths: &self.search_paths,
            optimization: self.optimization,
        }
    }

    pub fn has_source_options(&self) -> bool {
        self.target.is_some() || !self.search_paths.is_empty()
            || self.opt_seen || !self.views.is_empty()
    }
}
