mod artifact_cli;
mod bench;
mod bundle;
mod concurrency_rt;
mod dist;
mod image_inspection;
mod pipeline;
mod reflect_rt;
mod repl;
mod standalone_rt;
mod test_case;
mod workspace;

use artifact_cli::{Command as ArtifactCommand, Emit, Options as ArtifactOptions};
use flisp_common::artifact_output::StagedArtifact;
use flisp_codegen::{emit_llvm_ir, verify_elf64};
use flisp_common::{SymbolInterner, TargetTriple};
use flisp_gc::HeapConfig;
use flisp_ir::{CompilationInterface, InterfaceBinding, Package};
use flisp_opt::Optimization;
use flisp_runtime::{NativeProgram, NativeRuntime, RuntimeConfig};
use pipeline::{
    build_object_from_source, build_standalone_elf_from_source, compile_source,
    link_packages, module_name_from_path,
};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn print_usage() {
    println!("flisp — Kernel-inspired native Lisp toolchain");
    println!("\nUsage: flisp <command> [options]");
    println!("\nCommands:");
    println!("  build <file.fl> [--target T] [-I dir] [-o output] [-O0|-O2] [-g]");
    println!("  bundle <file.fl> [-I dir] [-o executable] [-O0|-O2]  (host-native full runtime)");
    println!("  dist <new-directory> --stdlib <dir>  (relocatable toolchain)");
    println!("  compile <file.fl> [--emit pkg|llvm|asm] [--target T] [-I dir] [-o out] [-O0|-O2] [-g]");
    println!("    Package mode writes a .flpkg object and a .fli compiler interface.");
    println!("  link <pkg1.flpkg> ... [--target T] [--entry main] [-o output]");
    println!("    Compilation defaults to the host; link uses the packages' target unless specified.");
    println!("  run <file.fl> [-I dir] [-O0|-O2] [--stress-gc] [--profile-alloc] [--trace-continuations]");
    println!("  run --wasm <image.wasm> [arg ...]  (Node.js reference host)");
    println!("  test [file.fl|directory] [--target T] [-I dir] [-O0|-O2]");
    println!("  inspect <file.fl|pkg.flpkg|interface.fli> [--target T] [-I dir] [-O0|-O2] [--layouts] [--effects] [--calls] [--ssa] [--llvm] [--asm] [--roots]");
    println!("  inspect <executable>  (ELF64, PE32+, or WebAssembly; no source required)");
    println!("  repl [-I dir] [-O0|-O2]");
    println!("  bench [--target wasm32|host] [--applications] [--smoke]");
}

fn main() -> ExitCode {
    let builder = std::thread::Builder::new()
        .name("flisp-main".into())
        .stack_size(32 * 1024 * 1024);
    let handle = builder.spawn(|| {
        match bundle::read_current_executable() {
            Ok(Some(program)) => run_bundled(program),
            Ok(None) => run_cli(),
            Err(err) => Err(err),
        }
    });
    let result = match handle {
        Ok(h) => match h.join() {
            Ok(res) => res,
            Err(payload) => std::panic::resume_unwind(payload),
        },
        Err(e) => Err(format!("failed to spawn main worker thread: {e}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "build" => cmd_build(&args[1..]),
        "bundle" => cmd_bundle(&args[1..]),
        "dist" => dist::run(&args[1..]),
        "compile" => cmd_compile(&args[1..]),
        "link" => cmd_link(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "test" => test_case::run_suite(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "repl" => cmd_repl(&args[1..]),
        "bench" => bench::run_benchmarks(&args[1..]),
        "__compile-eval" => cmd_compile_eval(&args[1..]),
        other => Err(format!("unknown command `{other}` (try `flisp --help`)")),
    }
}

fn cmd_repl(args: &[String]) -> Result<(), String> {
    let mut opts = repl::ReplOptions::default();
    let mut opt_set = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-O0" => {
                if opt_set {
                    return Err("duplicate flag `-O0` / `-O2`".into());
                }
                opts.optimization = Optimization::None;
                opt_set = true;
                i += 1;
            }
            "-O2" => {
                if opt_set {
                    return Err("duplicate flag `-O0` / `-O2`".into());
                }
                opts.optimization = Optimization::Full;
                opt_set = true;
                i += 1;
            }
            "-I" => {
                let p = args.get(i + 1).ok_or("-I requires a directory path")?;
                if p.is_empty() || p.starts_with('-') {
                    return Err(format!("-I requires a directory path, got `{p}`"));
                }
                opts.search_paths.push(PathBuf::from(p));
                i += 2;
            }
            other => return Err(format!("unknown option `{other}` for `repl`")),
        }
    }
    repl::run_repl(opts);
    Ok(())
}

fn cmd_compile_eval(args: &[String]) -> Result<(), String> {
    let mut target: Option<TargetTriple> = None;
    let mut optimization: Option<Optimization> = None;
    let mut search_paths: Vec<PathBuf> = Vec::new();
    let mut positional: Vec<&str> = Vec::new();
    let mut allow_flags = true;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if allow_flags {
            match arg {
                "--" => {
                    allow_flags = false;
                    i += 1;
                    continue;
                }
                "--target" => {
                    if target.is_some() {
                        return Err("duplicate `--target` option".into());
                    }
                    let t = args.get(i + 1).ok_or("--target requires a target triple")?;
                    target = Some(
                        TargetTriple::parse(t).ok_or_else(|| format!("unknown target `{t}`"))?,
                    );
                    i += 2;
                    continue;
                }
                "-O0" => {
                    if optimization.is_some() {
                        return Err("duplicate flag `-O0` / `-O2`".into());
                    }
                    optimization = Some(Optimization::None);
                    i += 1;
                    continue;
                }
                "-O2" => {
                    if optimization.is_some() {
                        return Err("duplicate flag `-O0` / `-O2`".into());
                    }
                    optimization = Some(Optimization::Full);
                    i += 1;
                    continue;
                }
                "-I" => {
                    let p = args.get(i + 1).ok_or("-I requires a directory path")?;
                    if p.is_empty() || p.starts_with('-') {
                        return Err("-I requires a directory path".into());
                    }
                    search_paths.push(PathBuf::from(p));
                    i += 2;
                    continue;
                }
                other if other.starts_with('-') => {
                    return Err(format!("unknown __compile-eval option `{other}`"));
                }
                _ => {}
            }
        }
        positional.push(arg);
        i += 1;
    }
    if positional.len() != 2 {
        return Err("usage: flisp __compile-eval [--target T] [-O0|-O2] [-I dir]... <input.fl> <output.bin>".into());
    }
    let src = std::fs::read_to_string(positional[0])
        .map_err(|e| format!("read eval source `{}`: {e}", positional[0]))?;
    let options = pipeline::CompileOptions {
        target: target.unwrap_or_else(TargetTriple::host),
        search_paths: &search_paths,
        optimization: optimization.unwrap_or(Optimization::Full),
    };
    let bytes = pipeline::compile_eval_image(&src, options)?;
    std::fs::write(positional[1], &bytes)
        .map_err(|e| format!("write eval image `{}`: {e}", positional[1]))?;
    Ok(())
}

fn cmd_bundle(args: &[String]) -> Result<(), String> {
    if !cfg!(any(
        all(target_arch = "x86_64", any(target_os = "linux", windows)),
        all(target_arch = "aarch64", target_os = "linux")
    )) {
        return Err("full-runtime executable bundles require an x86-64 Linux/Windows or AArch64 Linux host".into());
    }
    let flags = ArtifactOptions::parse(ArtifactCommand::Bundle, args)?;
    let input = flags.inputs[0];
    let path = Path::new(input);
    let name = module_name_from_path(path);
    let output = flags.output_or(|| format!("{name}{}", std::env::consts::EXE_SUFFIX));
    let src = std::fs::read_to_string(path).map_err(|e| format!("read `{input}`: {e}"))?;
    let options = flags.compile_options();
    let art = compile_source(&name, input, &src, options)?;
    let program = NativeProgram::compile(
        &art.ssa,
        art.syms,
        art.typed.type_defs,
        art.eval_instances,
        art.eval_type_functions,
        art.eval_protocol_defs,
        art.eval_protocol_impls,
        options.optimization,
    )?;
    bundle::write_executable(Path::new(output.as_ref()), &program)?;
    println!("bundled `{output}`");
    Ok(())
}

fn run_bundled(program: NativeProgram) -> Result<(), String> {
    let mut rt = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig::default(),
        task_id: 1,
        stream_stdout: true,
        argv: std::env::args_os().map(|arg| arg.to_string_lossy().into_owned()).collect(),
    });
    let val = rt.run_native_program(program).map_err(|e| e.to_string())?;
    print_run_result(&rt, val);
    Ok(())
}

fn executable_extension(target: TargetTriple) -> &'static str {
    match target {
        TargetTriple::Wasm32 => "wasm",
        TargetTriple::WindowsX86_64 => "exe",
        TargetTriple::LinuxX86_64 | TargetTriple::LinuxAarch64 => "elf",
    }
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    let flags = ArtifactOptions::parse(ArtifactCommand::Build, args)?;
    let input = flags.inputs[0];
    let path = Path::new(input);
    let src = std::fs::read_to_string(path).map_err(|e| format!("read `{input}`: {e}"))?;
    let options = flags.compile_options();
    let target = options.target;
    let mod_name = module_name_from_path(path);
    let out = flags.output_or(|| format!("{mod_name}.{}", executable_extension(target)));
    let output = Path::new(out.as_ref());
    let debug = flags.debug;
    if target == TargetTriple::Wasm32 {
        let bytes = pipeline::build_wasm_from_source(&mod_name, input, &src, options, debug)?;
        StagedArtifact::write(output, &bytes, false)?.publish()?;
        println!("built `{out}` ({} bytes, target={target}, format=WebAssembly)", bytes.len());
        return Ok(());
    }
    if target == TargetTriple::WindowsX86_64 {
        let bytes = pipeline::build_windows_pe_from_source(&mod_name, input, &src, options, debug)?;
        StagedArtifact::write(output, &bytes, true)?.publish()?;
        println!("built `{out}` ({} bytes, target={target}, format=PE32+)", bytes.len());
        return Ok(());
    }
    let (elf_out, art) = build_standalone_elf_from_source(&mod_name, input, &src, options, debug)?;

    let info = verify_elf64(&elf_out.elf_bytes)?;
    StagedArtifact::write(output, &elf_out.elf_bytes, true)?.publish()?;
    println!(
        "built `{out}` ({} bytes, rt={}B, code={}B, rodata={}B, target={}, machine={}, entry=0x{:x}, fp={}, BCE={}, peval_ops={})",
        elf_out.elf_bytes.len(),
        elf_out.runtime_size,
        elf_out.user_code_size,
        elf_out.rodata_size,
        target,
        info.machine,
        info.entry_vaddr,
        art.cache_fingerprint.short_hex(),
        art.opt_report.bounds_checks_eliminated,
        art.peval_report.operatives_eliminated
    );
    Ok(())
}

fn cmd_compile(args: &[String]) -> Result<(), String> {
    let flags = ArtifactOptions::parse(ArtifactCommand::Compile, args)?;
    let input = flags.inputs[0];
    let path = Path::new(input);
    let src = std::fs::read_to_string(path).map_err(|e| format!("read `{input}`: {e}"))?;
    let options = flags.compile_options();
    let mod_name = module_name_from_path(path);
    let data = match flags.emit {
        Emit::Package => {
            let out = flags.output_or(|| format!("{mod_name}.flpkg"));
            let out_path = Path::new(out.as_ref());
            let interface_out = out_path.with_extension("fli");
            if out_path == interface_out
                || (cfg!(windows) && out_path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("fli")))
            {
                return Err(format!("package output `{out}` would overwrite its compiler interface"));
            }
            let mut interface = Vec::new();
            let pkg = build_object_from_source(&mod_name, input, &src, options, Some(&mut interface), flags.debug)?;
            let object = StagedArtifact::write(out_path, &pkg.encode(), false)?;
            let interface = StagedArtifact::write(&interface_out, &interface, false)?;
            object.publish()?;
            interface.publish()?;
            println!("wrote `{out}` (iface={})", pkg.interface_fingerprint.short_hex());
            return Ok(());
        }
        Emit::Llvm => {
            let art = compile_source(&mod_name, input, &src, options)?;
            emit_llvm_ir(&art.ssa, options.target)
        }
        Emit::Assembly => {
            let art = compile_source(&mod_name, input, &src, options)?;
            let (_, listing) = pipeline::inspect_native(options.target, &art.ssa, true)?;
            listing
        }
    };
    if let Some(out) = flags.output() {
        StagedArtifact::write(Path::new(out), data.as_bytes(), false)?.publish()?;
    } else {
        print!("{data}");
    }
    Ok(())
}

fn cmd_link(args: &[String]) -> Result<(), String> {
    let flags = ArtifactOptions::parse(ArtifactCommand::Link, args)?;
    let mut pkgs = Vec::with_capacity(flags.inputs.len());
    for &input in &flags.inputs {
        let bytes = std::fs::read(input).map_err(|e| format!("read `{input}`: {e}"))?;
        pkgs.push(Package::decode(&bytes).map_err(|e| format!("invalid package `{input}`: {e}"))?);
    }
    let target = flags.target.unwrap_or(pkgs[0].target);
    let out = flags.output_or(|| format!("a.{}", executable_extension(target)));
    let linked = link_packages(&pkgs, target, flags.entry.unwrap_or("main"))?;
    if target.is_linux() {
        verify_elf64(&linked.bytes)?;
    }
    StagedArtifact::write(Path::new(out.as_ref()), &linked.bytes, target != TargetTriple::Wasm32)?.publish()?;
    println!(
        "linked `{out}` ({} pkgs -> {} bytes, target={}, relocations={}, descs={}, roots={}, fp={})",
        pkgs.len(),
        linked.bytes.len(),
        target,
        linked.resolved_relocs,
        linked.descriptor_count,
        linked.stack_map_count,
        linked.image_fingerprint.short_hex()
    );
    Ok(())
}

const WASM_PLATFORM: &str = include_str!("wasm_platform.js");

fn ensure_wasm_platform_file() -> Result<PathBuf, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NONCE: AtomicU64 = AtomicU64::new(0);
    let hash = flisp_common::Fingerprint::hash_bytes(WASM_PLATFORM.as_bytes()).short_hex();
    let dir = std::env::temp_dir();
    let path = dir.join(format!("flisp-wasm-platform-{hash}.cjs"));
    if path.is_file() {
        return Ok(path);
    }
    let seq = NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        "flisp-wasm-platform-{hash}-{}-{seq}.tmp",
        std::process::id()
    ));
    std::fs::write(&tmp, WASM_PLATFORM.as_bytes())
        .map_err(|e| format!("write WebAssembly host runtime `{}`: {e}", tmp.display()))?;
    match std::fs::rename(&tmp, &path) {
        Ok(()) => Ok(path),
        Err(rename_err) => {
            let _ = std::fs::remove_file(&tmp);
            if path.is_file() {
                Ok(path)
            } else {
                Err(format!(
                    "publish WebAssembly host runtime `{}`: {rename_err}",
                    path.display()
                ))
            }
        }
    }
}

fn wasm_command(image: &Path, entry: &str) -> Result<std::process::Command, String> {
    let rt_path = ensure_wasm_platform_file()?;
    let script = format!(
        "const {{ loadFlispWasm, runFlispWasm }} = require(process.env.FLISP_WASM_RT);\n{entry}"
    );
    let mut command = std::process::Command::new("node");
    command.env("FLISP_WASM_RT", rt_path);
    if std::env::var_os("FLISP_BIN").is_none()
        && let Ok(exe) = std::env::current_exe()
    {
        command.env("FLISP_BIN", exe);
    }
    command.args(["-e", &script, "--"]).arg(image);
    Ok(command)
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if let [flag, args @ ..] = args && flag == "--wasm" {
        let (image, guest_args) = args.split_first().ok_or("run --wasm requires a WebAssembly image")?;
        let mut command = wasm_command(
            Path::new(image),
            "process.exitCode = runFlispWasm(process.argv[1], process.argv.slice(2));",
        )?;
        let status = command.args(guest_args).status().map_err(|e| format!("launch Node.js for `{image}`: {e}"))?;
        match status.code() {
            Some(0) => return Ok(()),
            Some(code) => std::process::exit(code),
            None => return Err(format!("WebAssembly host for `{image}` terminated with {status}")),
        }
    }
    let mut input: Option<String> = None;
    let mut stress_gc = false;
    let mut profile_alloc = false;
    let mut trace_continuations = false;
    let mut optimization = Optimization::Full;
    let mut opt_set = false;
    let mut search_paths = Vec::new();
    let mut user_args = Vec::new();
    let mut i = 0usize;
    let mut passthrough = false;
    while i < args.len() {
        let a = &args[i];
        if passthrough {
            if input.is_none() {
                input = Some(a.clone());
            } else {
                user_args.push(a.clone());
            }
            i += 1;
            continue;
        }
        match a.as_str() {
            "--" => {
                passthrough = true;
                i += 1;
            }
            "-O0" => {
                if opt_set {
                    return Err("duplicate flag `-O0` / `-O2`".into());
                }
                optimization = Optimization::None;
                opt_set = true;
                i += 1;
            }
            "-O2" => {
                if opt_set {
                    return Err("duplicate flag `-O0` / `-O2`".into());
                }
                optimization = Optimization::Full;
                opt_set = true;
                i += 1;
            }
            "--stress-gc" => {
                if stress_gc {
                    return Err("duplicate flag `--stress-gc`".into());
                }
                stress_gc = true;
                i += 1;
            }
            "--profile-alloc" => {
                if profile_alloc {
                    return Err("duplicate flag `--profile-alloc`".into());
                }
                profile_alloc = true;
                i += 1;
            }
            "--trace-continuations" => {
                if trace_continuations {
                    return Err("duplicate flag `--trace-continuations`".into());
                }
                trace_continuations = true;
                i += 1;
            }
            "-I" => {
                let p = args.get(i + 1).ok_or("-I requires a directory path")?;
                if p.is_empty() || p.starts_with('-') {
                    return Err("-I requires a directory path".into());
                }
                search_paths.push(PathBuf::from(p));
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option `{other}` for `run` (pass program arguments after `--`)"));
            }
            _ => {
                if input.is_none() {
                    input = Some(a.clone());
                } else {
                    user_args.push(a.clone());
                }
                i += 1;
            }
        }
    }
    let input = input.ok_or("run requires an input .fl file")?;
    let src = std::fs::read_to_string(&input).map_err(|e| format!("read `{input}`: {e}"))?;
    let mut user_argv = Vec::with_capacity(1 + user_args.len());
    user_argv.push(input.clone());
    user_argv.extend(user_args);

    let mut rt = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig {
            stress_gc,
            ..HeapConfig::default()
        },
        task_id: 1,
        stream_stdout: true,
        argv: user_argv,
    });
    rt.module_search_paths = search_paths;
    rt.set_optimization(optimization);
    if profile_alloc {
        rt.enable_allocation_profile();
    }
    if trace_continuations {
        rt.enable_continuation_tracing();
    }
    let result = rt.compile_and_run_source("main", &input, &src);
    for event in rt.take_continuation_traces() {
        eprintln!("[continuation {}:{} {:?}]", event.task, event.continuation, event.action);
        for frame in event.frames {
            let inline = if frame.inlined { " [inline]" } else { "" };
            if let Some(site) = frame.source {
                eprintln!("  {}:{}:{}: {}{inline}", site.file, site.line, site.column, frame.function);
            } else {
                eprintln!("  {}{inline}", frame.function);
            }
        }
    }
    let val = result.map_err(|e| e.to_string())?;
    print_run_result(&rt, val);
    if profile_alloc {
        let s = &rt.heap.stats;
        println!(
            "[profile] allocs={} bytes={} minor={} major={} peak_live={}",
            s.total_allocs,
            s.total_alloc_bytes,
            s.minor_collections,
            s.major_collections,
            s.peak_live_bytes
        );
        for row in rt.allocation_profile() {
            let site = row.site.map_or_else(
                || "<unknown>".to_owned(),
                |s| format!("{}:{}:{}", s.file, s.line, s.column),
            );
            println!(
                "[profile] site={site} type={} allocs={} bytes={}",
                row.type_name, row.allocations, row.bytes,
            );
        }
    }
    Ok(())
}

fn print_run_result(rt: &NativeRuntime, val: flisp_runtime::Value) {
    for s in &rt.stdout {
        print!("{s}");
    }
    if !matches!(val, flisp_runtime::Value::Unit) {
        println!("{}", val.display(&rt.heap, &rt.syms));
    }
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let flags = ArtifactOptions::parse(ArtifactCommand::Inspect, args)?;
    let input = flags.inputs[0];
    let bytes = std::fs::read(input).map_err(|e| format!("read `{input}`: {e}"))?;
    if input.ends_with(".fli") {
        if flags.has_source_options() { return Err("source inspection options are not available for compiler interfaces".into()); }
        let mut symbols = SymbolInterner::new();
        let interface = CompilationInterface::decode(&bytes, &mut symbols)
            .map_err(|e| format!("invalid interface `{input}`: {e}"))?;
        println!("Compiler interface: {}", symbols.resolve(interface.module));
        println!("  Target: {}", interface.target);
        println!("  Requires initialization: {}", interface.initialization_required);
        println!("  Exports ({}):", interface.exports.len());
        for (name, binding) in interface.exports {
            let name = symbols.resolve(name);
            match binding {
                InterfaceBinding::Value { owner, symbol, signature } => {
                    let kind = if signature.entry.is_some() { "function" } else { "global" };
                    let ty = signature.ty.format(&symbols, &interface.types);
                    println!("    - {name} : {ty} [{kind} {}::{}]", symbols.resolve(owner), symbols.resolve(symbol));
                }
                InterfaceBinding::Type(id) => {
                    let params = interface.types[id.0 as usize].type_params.len();
                    println!("    - {name} [nominal type, {params} parameters]");
                }
                InterfaceBinding::TypeFunction(id) => {
                    let params = interface.type_functions[id].params.len();
                    println!("    - {name} [type function, {params} parameters]");
                }
                InterfaceBinding::RecordCtor(_) | InterfaceBinding::VariantCtor { .. } => {
                    println!("    - {name} [constructor]");
                }
                InterfaceBinding::FieldGet(..) => println!("    - {name} [field getter]"),
                InterfaceBinding::FieldSet(..) => println!("    - {name} [field setter]"),
                InterfaceBinding::Protocol(id) => {
                    let methods = interface.protocols[id.0 as usize].methods.len();
                    println!("    - {name} [protocol, {methods} methods]");
                }
                InterfaceBinding::ProtocolMethod { proto_id, .. } => {
                    let pname = symbols.resolve(interface.protocols[proto_id.0 as usize].name);
                    println!("    - {name} [protocol method of {pname}]");
                }
            }
        }
        return Ok(());
    }
    if input.ends_with(".flpkg") {
        if flags.has_source_options() { return Err("source inspection options are not available for packages".into()); }
        let pkg = Package::decode(&bytes)?;
        let wasm = (pkg.target == TargetTriple::Wasm32)
            .then(|| flisp_codegen::wasm::inspect_wasm_object(&pkg.native_code)).transpose()?;
        println!("Package: {}", pkg.name);
        println!("  Target               : {}", pkg.target);
        println!("  Source fingerprint   : {}", pkg.source_fingerprint);
        println!("  Interface fingerprint: {}", pkg.interface_fingerprint);
        println!("  Repr fingerprint     : {}", pkg.repr_fingerprint);
        println!("  Exports ({}):", pkg.exports.len());
        for e in &pkg.exports {
            let address = if wasm.is_some() { format!("function #{}", e.code_offset) } else { format!("@+0x{:x}", e.code_offset) };
            println!("    - {} : {} ! {} [{address}]", e.name, e.type_sig, e.effects);
        }
        println!("  Imports ({}):", pkg.imports.len());
        for import in &pkg.imports {
            println!("    - {}::{} [{}]", import.module, import.name, import.signature.short_hex());
        }
        if let Some(info) = &wasm {
            println!("  Wasm: {} types, {} definitions, {} globals, {} index relocations",
                info.types, info.definitions, info.globals, info.relocations);
        } else {
            println!("  Direct relocations: {}", pkg.relocations.len());
            println!("  Global slots: {}; data relocations: {}", pkg.data.globals.len(), pkg.data.relocations.len());
        }
        for global in pkg.data.globals.iter().filter(|global| global.exported) {
            println!("    - {} : {}", global.name, global.type_sig);
        }
        if let Some(offset) = pkg.data.initializer {
            if wasm.is_some() {
                println!("  Initializer: function #{offset}");
            } else {
                println!("  Initializer: +0x{offset:x}");
            }
        }
        if !pkg.data.runtime_dependencies.is_empty() {
            println!("  Runtime dependencies:");
            for dependency in &pkg.data.runtime_dependencies {
                let suffix = if dependency.initialization_required { " (required initializer)" } else { "" };
                println!("    - {}{suffix}", dependency.module);
            }
        }
        println!("  Descriptors ({}):", pkg.descriptors.len());
        for d in &pkg.descriptors {
            println!(
                "    - {:?} `{}` size={} align={} ptr_free={} fp={}",
                d.id,
                d.name,
                d.payload_size,
                d.align,
                d.is_pointer_free,
                d.fingerprint.short_hex()
            );
        }
        println!("  Stack maps: {} entries", pkg.stack_maps.len());
        if !pkg.data.debug.is_empty() {
            println!("  Debug info: {} functions across {} file(s)", pkg.data.debug.functions.len(), pkg.data.debug.files.len());
        }
        return Ok(());
    }

    if !input.ends_with(".fl")
        && let Some(image) = image_inspection::describe(&bytes)
    {
        if flags.has_source_options() {
            return Err("source inspection options are not available for executable images".into());
        }
        print!("{}", image.map_err(|e| format!("invalid executable `{input}`: {e}"))?);
        return Ok(());
    }
    let src = std::str::from_utf8(&bytes).map_err(|e| format!("read Flisp source `{input}`: {e}"))?;
    let options = flags.compile_options();
    let target = options.target;
    let art = compile_source("inspect", input, src, options)?;
    let views = &flags.views;
    let show_all = views.is_empty();

    if show_all || views.contains(&"--effects") {
        println!("=== Functions, Types, Effects & Entry Conventions ===");
        for f in &art.ssa.functions {
            println!(
                "  fn {} : -> {:?}  effects={}  entry={:?}  vec_loops={}",
                f.name,
                f.ret_ty,
                f.effects,
                f.entry_conv,
                f.vectorizable_loops.len()
            );
        }
        println!(
            "  Peval: operatives_elim={} evals_elim={} expects_elim={} closures_inlined={}",
            art.peval_report.operatives_eliminated,
            art.peval_report.evals_eliminated,
            art.peval_report.expects_eliminated,
            art.peval_report.closures_inlined
        );
        println!(
            "  SSA  : consts_folded={} hoisted={} BCE={} GVN={} stack_alloc={} wb_elided={}",
            art.opt_report.constants_folded,
            art.opt_report.insts_hoisted,
            art.opt_report.bounds_checks_eliminated,
            art.opt_report.gvn_eliminated,
            art.opt_report.stack_allocs_promoted,
            art.opt_report.write_barriers_elided
        );
    }
    if show_all || views.contains(&"--layouts") {
        println!("\n=== Type Layouts & Descriptors ===");
        for d in &art.ssa.descriptors {
            println!(
                "  {:?} {} payload={}B align={}B ptr_free={} sum={:?} fp={}",
                d.id,
                d.name,
                d.payload_size,
                d.align,
                d.is_pointer_free,
                d.sum_encoding,
                d.fingerprint.short_hex()
            );
        }
    }
    if show_all || views.contains(&"--calls") {
        print_call_targets(&art);
    }
    if views.contains(&"--ssa") {
        println!("\n=== SSA IR ===\n{:#?}", art.ssa.functions);
    }
    if views.contains(&"--llvm") {
        println!("\n=== LLVM IR ({target}) ===\n{}", emit_llvm_ir(&art.ssa, target));
    }
    let asm = views.contains(&"--asm");
    let roots = views.contains(&"--roots");
    if asm || roots {
        let (stack_maps, listing) = pipeline::inspect_native(target, &art.ssa, asm)?;
        if asm {
            println!("\n=== Disassembly ({target}) ===\n{listing}");
        }
        if roots {
            println!("\n=== GC Safepoint Stack Maps ({} entries) ===", stack_maps.len());
            for sm in &stack_maps {
                println!(
                    "  pc=+0x{:x} regs={:?} slots={:?}",
                    sm.pc_offset, sm.live_ref_regs, sm.live_ref_slots
                );
            }
        }
    }
    Ok(())
}

fn print_call_targets(art: &pipeline::CompileArtifacts) {
    use flisp_ir::{InstOp, Terminator};
    println!("\n=== Call Targets ===");
    let functions = &art.ssa.functions;
    let prefix = |origin| {
        let span = art.origins.primary_span(origin);
        if origin != flisp_common::OriginId::DUMMY
            && let Some(file) = art.sources.get(span.file)
            && file.src.is_char_boundary(span.start as usize)
        {
            print!("  {}:{}: ", file.name, file.line_col(span.start));
        } else {
            print!("  ");
        }
    };
    for f in functions {
        for block in f.rpo().into_iter().map(|id| f.block(id)) {
            for inst in &block.insts {
                let target = match inst.op {
                    InstOp::CallDirect { func, .. } => functions[func.0 as usize].name.as_str(),
                    InstOp::CallIndirect { .. } => "<indirect>",
                    InstOp::Operate { .. } => "<operative>",
                    _ => continue,
                };
                prefix(inst.origin);
                println!("{} -> {target}", f.name);
            }
            match block.term {
                Terminator::TailCallDirect { func, origin, .. } => {
                    let callee = &functions[func.0 as usize];
                    prefix(origin);
                    println!("{} -> {} [tail, {:?}]", f.name, callee.name, callee.entry_conv);
                }
                Terminator::TailCallIndirect { origin, .. } => {
                    prefix(origin);
                    println!("{} -> <indirect> [tail]", f.name);
                }
                _ => {}
            }
        }
    }
}
