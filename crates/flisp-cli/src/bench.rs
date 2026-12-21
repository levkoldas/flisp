use crate::pipeline::{CompileOptions, build_object_from_source, compile_source, link_packages};
use crate::workspace::Workspace;
use flisp_codegen::JitModule;
use flisp_common::{DiagnosticBag, FileId, OriginTable, SymbolInterner, TargetTriple};
use flisp_expand::ModuleSearchPaths;
use flisp_gc::stats::PauseSummary;
use flisp_gc::HeapConfig;
use flisp_ir::{FuncId, InstOp, SsaModule, Terminator};
use flisp_runtime::{NativeProgram, NativeRuntime, RuntimeConfig, Value};
use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::io;
#[cfg(any(target_os = "linux", windows))]
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::Command;
#[cfg(any(target_os = "linux", windows))]
use std::process::{Child, Stdio};
use std::ptr::NonNull;
use std::time::{Duration, Instant};

mod applications;
mod wasm;

/// An optimized C shared library lets both backends use the exact same inputs,
/// caller, timer, and preallocated storage. Calls across it cannot be hoisted
/// out of the timed loops by optimizing the Rust harness or C kernels.
pub fn run_benchmarks(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: flisp bench [--target wasm32|host] [--applications] [--smoke]";
    let mut flags = args.iter();
    let mut smoke = false;
    let mut applications = false;
    let mut target = None;
    while let Some(flag) = flags.next() {
        match flag.as_str() {
            "--smoke" if !smoke => smoke = true,
            "--applications" if !applications => applications = true,
            "--target" if target.is_none() => {
                let value = flags.next().ok_or(USAGE)?;
                target = Some(TargetTriple::parse(value).ok_or_else(|| format!("unknown benchmark target `{value}`"))?);
            }
            _ => return Err(USAGE.into()),
        }
    }
    let host = TargetTriple::host();
    let target = target.unwrap_or(host);
    if target == TargetTriple::Wasm32 && !applications {
        return wasm::run(smoke);
    }
    if target != host {
        return Err(format!("no benchmark runner for {target} on {host}"));
    }
    if !cfg!(any(
        all(target_arch = "x86_64", any(target_os = "linux", windows)),
        all(target_arch = "aarch64", target_os = "linux")
    )) {
        return Err("bench requires an x86-64 Linux/Windows or AArch64 Linux host".into());
    }
    if applications {
        return applications::run(target, smoke);
    }
    let choose = |small, full| if smoke { small } else { full };
    let iterations = choose(256, 5);
    let pairs = choose(4, 24);
    let n = choose(257, 1_000_003);
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "gcc".into());
    println!(
        "{target}: Flisp native vs {} -O3 ({})",
        compiler.to_string_lossy(),
        if smoke { "smoke; timings are illustrative" } else { "full" }
    );
    #[cfg(target_arch = "x86_64")]
    print_cpu();
    let temp = Workspace::temporary("bench")?;
    let c_source = temp.path.join("kernels.c");
    fs::write(&c_source, C_KERNELS).map_err(|e| format!("writing {}: {e}", c_source.display()))?;
    let oracle = compile_oracle(&compiler, &temp.path, &c_source)?;
    let c = Kernels::bind(|name| oracle.symbol(name))?;
    let jit = compile_kernels(target)?;
    let native = Kernels::bind(|name| {
        jit.fn_ptr(name)
            .map(|p| p.cast())
            .ok_or_else(|| format!("Flisp benchmark kernel `{name}` is missing"))
    })?;

    let numbers: Vec<u64> = (0..n).map(|i| (37 * i as u64 + 11) & 1023).collect();
    let number_ptr = numbers.as_ptr();
    let number_bytes = std::mem::size_of_val(numbers.as_slice());
    compare_reduction(
        "sum-u64",
        Work { n, iterations, pairs, storage_bytes: number_bytes },
        numbers.iter().sum(),
        || unsafe { (native.sum_u64)(number_ptr, n) },
        || unsafe { (c.sum_u64)(number_ptr, n) },
    )?;
    compare_reduction(
        "specialized callback pipeline",
        Work { n, iterations, pairs, storage_bytes: number_bytes },
        numbers.iter().map(|&x| 4 * x + 3).sum(),
        || unsafe { (native.pipeline)(number_ptr, n) },
        || unsafe { (c.pipeline)(number_ptr, n) },
    )?;
    compare_reduction(
        "specialized operative clamp",
        Work { n, iterations, pairs, storage_bytes: number_bytes },
        numbers.iter().map(|&x| x.saturating_sub(500)).sum(),
        || unsafe { (native.clamp)(number_ptr, n) },
        || unsafe { (c.clamp)(number_ptr, n) },
    )?;
    drop(numbers);

    let text_len = choose(269, 4_000_003);
    let text: Vec<u8> = TEXT_RECORD.iter().copied().cycle().take(text_len).collect();
    let text_ptr = text.as_ptr();
    compare_reduction(
        "text scan (count newlines)",
        Work { n: text_len, iterations, pairs, storage_bytes: text.len() },
        text.iter().filter(|&&b| b == b'\n').count() as u64,
        || unsafe { (native.byte_count)(text_ptr, text_len, b'\n') },
        || unsafe { (c.byte_count)(text_ptr, text_len, b'\n') },
    )?;
    drop(text);

    let record_len = choose(131, 250_003);
    let records: Vec<_> = (0..record_len)
        .map(|i| Node { header: 0, len: 2, value: i as i64 - 11, weight: (i % 13 + 1) as i64 })
        .collect();
    // ReadSlice<Node> contains references, not inline records. Both versions
    // walk this pointer table and read the same two unboxed fields of each node.
    let refs: Vec<*const Node> = records.iter().rev().map(std::ptr::from_ref).collect();
    let record_ptr = refs.as_ptr();
    let record_bytes = std::mem::size_of_val(records.as_slice()) + std::mem::size_of_val(refs.as_slice());
    compare_reduction(
        "record traversal (weighted sum)",
        Work { n: record_len, iterations, pairs, storage_bytes: record_bytes },
        records.iter().map(|r| r.value * r.weight).sum::<i64>() as u64,
        || unsafe { (native.record_sum)(record_ptr, record_len) as u64 },
        || unsafe { (c.record_sum)(record_ptr, record_len) as u64 },
    )?;
    drop((refs, records));

    for (name, src, dst) in [
        ("transform (disjoint)", 1, n + 2),
        ("transform (in-place)", 1, 1),
        ("transform (shift left)", 2, 1),
        ("transform (shift right)", 1, 2),
    ] {
        let (flisp, baseline) = if src < dst && dst - src < n {
            (native.scale_backward, c.scale_backward)
        } else {
            (native.scale_forward, c.scale_forward)
        };
        let mut storage = vec![0; src.max(dst) + n + 1];
        let work = Work { n, iterations, pairs, storage_bytes: std::mem::size_of_val(storage.as_slice()) };
        let backends = [flisp, baseline];
        for (i, &scale) in backends.iter().enumerate() {
            reset_transform(&mut storage);
            run_transform(&mut storage, work.n, src, dst, scale);
            verify_transform(&storage, work.n, src, dst)
                .map_err(|e| format!("{name}, {}: {e}", BACKENDS[i]))?;
        }
        compare_paired(name, work, "preallocated payload", |i| {
            Ok(measure_transform(&mut storage, work, src, dst, backends[i]))
        })?;
    }

    #[cfg(any(target_os = "linux", windows))]
    bench_packed_scan(&compiler, &temp.path, &c_source, target, smoke, pairs)?;

    println!("\nCompiler and allocation workloads (no C comparison or process peak measurements)");
    bench_reader(choose(3, 500))?;
    bench_corpus(target, choose(1, 8))?;
    bench_objects(&temp.path, choose(24, 192), choose(3, 9))?;
    bench_gc(target, choose(1027, 100_000), choose(4, 64), choose(4096, 512 * 1024))?;
    Ok(())
}

const TEXT_RECORD: &[u8] = b"record=42,status=ok\n";

#[cfg(target_arch = "x86_64")]
fn print_cpu() {
    use std::arch::x86_64::__cpuid;

    let mut bytes = [0; 48];
    if __cpuid(0x8000_0000).eax >= 0x8000_0004 {
        for (i, chunk) in bytes.chunks_exact_mut(16).enumerate() {
            let regs = __cpuid(0x8000_0002 + i as u32);
            for (word, reg) in chunk.chunks_exact_mut(4).zip([regs.eax, regs.ebx, regs.ecx, regs.edx]) {
                word.copy_from_slice(&reg.to_le_bytes());
            }
        }
        let brand = std::str::from_utf8(&bytes).unwrap_or("").trim_matches([' ', '\0']);
        if !brand.is_empty() {
            println!("Execution CPU: {brand}");
            return;
        }
    }
    println!("Execution CPU: x86-64 (model not reported by CPUID)");
}

#[repr(C)]
struct Node {
    // Header and length match the x86-64 native record field offsets. The
    // benchmark does not register or trace these immutable host objects.
    header: u64,
    len: u64,
    value: i64,
    weight: i64,
}

type Reduction = unsafe extern "C" fn(*const u64, usize) -> u64;
type Scale = unsafe extern "C" fn(*mut u64, usize, *const u64, usize);

struct Kernels {
    sum_u64: Reduction,
    pipeline: Reduction,
    clamp: Reduction,
    byte_count: unsafe extern "C" fn(*const u8, usize, u8) -> u64,
    record_sum: unsafe extern "C" fn(*const *const Node, usize) -> i64,
    scale_forward: Scale,
    scale_backward: Scale,
}

impl Kernels {
    // The Flisp and C fixtures below define the same native entry signatures.
    fn bind(mut symbol: impl FnMut(&str) -> Result<*const c_void, String>) -> Result<Self, String> {
        macro_rules! entry {
            ($name:ident) => {{
                let ptr = symbol(stringify!($name))?;
                unsafe { std::mem::transmute(ptr) }
            }};
        }
        Ok(Self {
            sum_u64: entry!(sum_u64),
            pipeline: entry!(pipeline),
            clamp: entry!(clamp),
            byte_count: entry!(byte_count),
            record_sum: entry!(record_sum),
            scale_forward: entry!(scale_forward),
            scale_backward: entry!(scale_backward),
        })
    }
}

fn compile_kernels(target: TargetTriple) -> Result<JitModule, String> {
    let artifact = compile_source("bench_kernels", "bench_kernels.fl", FLISP_KERNELS, CompileOptions::for_target(target))
        .map_err(|e| format!("compiling benchmark kernels: {e}"))?;
    verify_hot_entries(&artifact.ssa, artifact.ssa.functions.iter().filter(|f| f.is_exported).map(|f| f.id))?;
    println!("Kernel allocation: Flisp entries have no allocation effect; C uses caller-owned storage.");
    println!(
        "Flisp optimized kernels: bounds checks eliminated={}, vector idioms={}, callbacks inlined={}, operatives eliminated={}",
        artifact.opt_report.bounds_checks_eliminated,
        artifact.opt_report.vector_idioms_detected,
        artifact.peval_report.closures_inlined,
        artifact.peval_report.operatives_eliminated,
    );
    JitModule::compile(&artifact.ssa).map_err(|e| format!("loading Flisp benchmark kernels: {e}"))
}

/// Walk the closed, optimized call graph. A direct call may carry a
/// conservative source effect row, so inspect its selected body instead.
fn verify_hot_entries(ssa: &SsaModule, entries: impl IntoIterator<Item = FuncId>) -> Result<(), String> {
    let mut visited = vec![false; ssa.functions.len()];
    let mut work: Vec<_> = entries.into_iter().collect();
    while let Some(id) = work.pop() {
        let i = id.0 as usize;
        let f = &ssa.functions[i];
        if std::mem::replace(&mut visited[i], true) { continue; }
        if !f.has_body() { return Err(format!("benchmark reaches external function `{}`", f.name)); }
        for block in f.rpo().into_iter().map(|id| f.block(id)) {
            for inst in &block.insts {
                if let InstOp::CallDirect { func, .. } = inst.op {
                    work.push(func);
                } else if !inst.effect.is_safepoint_free() {
                    return Err(format!("benchmark `{}` reaches {:?} with effects {}", f.name, inst.op, inst.effect));
                }
            }
            match block.term {
                Terminator::TailCallDirect { func, .. } => work.push(func),
                Terminator::TailCallIndirect { .. } => return Err(format!("benchmark `{}` retains an indirect tail call", f.name)),
                _ => {}
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Work {
    n: usize,
    iterations: usize,
    pairs: usize,
    storage_bytes: usize,
}

struct Sample {
    elapsed: Duration,
    checksum: u64,
}

const BACKENDS: [&str; 2] = ["Flisp", "C -O3"];

fn compare_reduction(
    name: &str, work: Work, expected: u64, mut native: impl FnMut() -> u64, mut c: impl FnMut() -> u64,
) -> Result<(), String> {
    let mut run = |i| if i == 0 { native() } else { c() };
    let check = |i: usize, actual: u64, expected: u64| {
        if actual == expected {
            Ok(())
        } else {
            Err(format!("{name}, {}: checksum {actual:#018x}, expected {expected:#018x}", BACKENDS[i]))
        }
    };
    for i in 0..BACKENDS.len() {
        check(i, run(i), expected)?;
    }
    compare_paired(name, work, "preallocated payload", |i| {
        let start = Instant::now();
        let checksum = (0..work.iterations).fold(0u64, |acc, _| acc.wrapping_add(run(i)));
        let elapsed = start.elapsed();
        check(i, checksum, expected.wrapping_mul(work.iterations as u64))?;
        Ok(Sample { elapsed, checksum })
    })
}

fn scale_value(x: u64) -> u64 {
    x.wrapping_mul(3).wrapping_add(1)
}

fn reset_transform(storage: &mut [u64]) {
    for (i, x) in storage.iter_mut().enumerate() {
        *x = i as u64 + 1;
    }
}

fn run_transform(storage: &mut [u64], n: usize, src: usize, dst: usize, scale: Scale) {
    // Both ranges are within `storage`. Raw pointers, not disjoint Rust
    // references, represent overlap across the native ABI.
    let data = storage.as_mut_ptr();
    unsafe { scale(data.add(dst), n, data.add(src), n) };
}

fn verify_transform(storage: &[u64], n: usize, src: usize, dst: usize) -> Result<(), String> {
    for (i, &x) in storage.iter().enumerate() {
        let expected = if (dst..dst + n).contains(&i) {
            scale_value((src + i - dst) as u64 + 1)
        } else {
            i as u64 + 1
        };
        if x != expected {
            return Err(format!("word {i}: got {x}, expected {expected}"));
        }
    }
    Ok(())
}

fn measure_transform(storage: &mut [u64], work: Work, src: usize, dst: usize, scale: Scale) -> Sample {
    reset_transform(storage);
    let start = Instant::now();
    for _ in 0..work.iterations {
        run_transform(storage, work.n, src, dst, scale);
    }
    let elapsed = start.elapsed();
    // Include unmodified source words and guards as well as the destination.
    let checksum = storage.iter().fold(0u64, |acc, &x| acc.wrapping_mul(31).wrapping_add(x));
    Sample { elapsed, checksum }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let mid = values.len() / 2;
    (values[(values.len() - 1) / 2] + values[mid]) * 0.5
}

fn median_interval(sorted: &[f64]) -> Option<(f64, f64)> {
    let n = sorted.len();
    let mut p = 0.5_f64.powi(n as i32);
    let mut tail = 0.0;
    let mut k = 0;
    while k < n / 2 && tail + p <= 0.025 {
        tail += p;
        p *= (n - k) as f64 / (k + 1) as f64;
        k += 1;
    }
    (k > 0).then(|| (sorted[k - 1], sorted[n - k]))
}

fn first_in_pair(i: usize) -> usize {
    let block = (i / 2) as u32;
    let coin = (block ^ 0x9e37_79b9).wrapping_mul(0x85eb_ca6b) >> 31;
    (i & 1) ^ coin as usize
}

fn compare_paired(
    name: &str, work: Work, storage_label: &str, mut measure: impl FnMut(usize) -> Result<Sample, String>,
) -> Result<(), String> {
    let mut elapsed = [Vec::with_capacity(work.pairs), Vec::with_capacity(work.pairs)];
    let mut ratios = Vec::with_capacity(work.pairs);
    let mut checksum = None;
    for pair in 0..work.pairs + 2 {
        let first = first_in_pair(pair);
        for i in [first, 1 - first] {
            let sample = measure(i)?;
            if sample.checksum != *checksum.get_or_insert(sample.checksum) {
                return Err(format!("{name}, {}: checksum {:#018x} differs from {:#018x}", BACKENDS[i], sample.checksum, checksum.unwrap()));
            }
            if sample.elapsed.is_zero() {
                return Err(format!("{name}: {} elapsed time below timer resolution", BACKENDS[i]));
            }
            if let Some(index) = pair.checked_sub(2) {
                elapsed[i].push(sample.elapsed.as_secs_f64());
                if i != first {
                    ratios.push(elapsed[1][index] / elapsed[0][index]);
                }
            }
        }
    }
    let Work { n, iterations, pairs, storage_bytes } = work;
    println!("\n{name} ({pairs} paired samples, {n} items × {iterations} each, {storage_label}={storage_bytes} bytes):");
    let items = (n * iterations) as f64;
    for (backend, times) in BACKENDS.into_iter().zip(&mut elapsed) {
        let seconds = median(times);
        println!("  {backend:<5} {:>8.3} ms  {:>8.2} M items/s (median)", seconds * 1e3, items / (seconds * 1e6));
    }
    let speedup = median(&mut ratios);
    print!("  Flisp/C: {speedup:.3}x median throughput");
    if let Some((lo, hi)) = median_interval(&ratios) {
        print!(" (95% median interval {lo:.3}–{hi:.3}x)");
    }
    println!("  checksum={:#018x}", checksum.unwrap());
    Ok(())
}

fn rate(numerator: f64, denominator: f64) -> f64 {
    if denominator == 0.0 { f64::NAN } else { numerator / denominator }
}

#[cfg(any(target_os = "linux", windows))]
fn bench_packed_scan(
    compiler: &std::ffi::OsStr, dir: &Path, c_source: &Path, target: TargetTriple, smoke: bool, pairs: usize,
) -> Result<(), String> {
    let source = dir.join("file_scan.fl");
    fs::write(&source, FLISP_FILE_SCAN).map_err(|e| format!("writing {}: {e}", source.display()))?;
    let executables = ["file_scan_flisp", "file_scan_c"]
        .map(|name| dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX)));
    let flisp = std::env::current_exe().map_err(|e| format!("locate Flisp executable: {e}"))?;
    let mut bundle = Command::new(flisp);
    bundle.arg("bundle").arg(&source).arg("-o").arg(&executables[0]);
    run_build(&mut bundle, "building Flisp file scan bundle")?;
    compile_c(compiler, c_source, &executables[1], &["-DBENCH_FILE_SCAN"])?;

    println!("\nPacked file scan on {target}: Flisp full-runtime bundle vs standalone C -O3");
    for (backend, exe) in BACKENDS.into_iter().zip(&executables) {
        let size = fs::metadata(exe).map_err(|e| format!("stat {}: {e}", exe.display()))?.len();
        println!("  {backend} executable on disk: {size} bytes");
    }
    println!("  Each sample starts a fresh process, reads the same file, and checks byte sum, newline count and length.");
    println!("  Time: launch to flushed checksum (includes startup and file I/O; OS file cache is not controlled).");
    println!("  Memory: OS process high-water through checksum, including resident code, runtime and data,");
    println!("          excluding compilation and teardown; not executable size or managed live bytes.");

    let input = dir.join("input.log");
    let block = TEXT_RECORD.repeat(4096);
    let sizes = if smoke { [64 * 1024 + 7, 2 * 1024 * 1024 + 7] } else { [1024 * 1024 + 7, 32 * 1024 * 1024 + 7] };
    for n in sizes {
        let expected = write_scan_input(&input, &block, n)
            .map_err(|e| format!("writing {}: {e}", input.display()))?;
        let mut peaks = [Vec::with_capacity(pairs + 2), Vec::with_capacity(pairs + 2)];
        compare_paired("file scan (bytes)", Work { n, iterations: 1, pairs, storage_bytes: n }, "input file", |i| {
            let (sample, peak) =
                measure_scan(&executables[i], dir).map_err(|e| format!("{} file scan: {e}", BACKENDS[i]))?;
            if sample.checksum != expected {
                return Err(format!("{} file scan: checksum {:#018x}, expected {expected:#018x}", BACKENDS[i], sample.checksum));
            }
            peaks[i].push(peak);
            Ok(sample)
        })?;
        for (backend, values) in BACKENDS.into_iter().zip(&mut peaks) {
            let values = &mut values[2..];
            values.sort_unstable();
            let peak = u64::midpoint(values[(pairs - 1) / 2], values[pairs / 2]);
            println!("  {backend} {}: {peak} bytes median ({}–{} range)",
                process_memory::LABEL, values[0], values[pairs - 1]);
        }
    }
    Ok(())
}

#[cfg(any(target_os = "linux", windows))]
fn write_scan_input(path: &Path, block: &[u8], bytes: usize) -> io::Result<u64> {
    let mut file = fs::File::create(path)?;
    for _ in 0..bytes / block.len() {
        file.write_all(block)?;
    }
    file.write_all(&block[..bytes % block.len()])?;
    let digest = |data: &[u8]| data.iter().map(|&byte| {
        1 + 257 * u64::from(byte) + 65537 * u64::from(byte == b'\n')
    }).sum::<u64>();
    Ok(digest(TEXT_RECORD) * (bytes / TEXT_RECORD.len()) as u64
        + digest(&TEXT_RECORD[..bytes % TEXT_RECORD.len()]))
}

#[cfg(any(target_os = "linux", windows))]
fn measure_scan(exe: &Path, dir: &Path) -> Result<(Sample, u64), String> {
    let start = Instant::now();
    let mut child = Command::new(exe)
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("launching {}: {e}", exe.display()))?;
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    let read = stdout.read_line(&mut line);
    let elapsed = start.elapsed();
    // The child flushes its result, then waits for stdin EOF. This allows an
    // OS high-water query while it is still alive, not a sampled RSS maximum.
    let peak = if matches!(read, Ok(n) if n != 0) {
        process_memory::peak_bytes(&child)
    } else {
        Err("missing checksum output".into())
    };
    drop(child.stdin.take());
    let mut rest = String::new();
    let drain = stdout.read_to_string(&mut rest);
    let status = child.wait().map_err(|e| format!("waiting for process: {e}"))?;
    if !status.success() {
        return Err(format!("process exited with {status}"));
    }
    read.map_err(|e| format!("reading checksum: {e}"))?;
    drain.map_err(|e| format!("reading remaining process output: {e}"))?;
    let checksum = line.trim_end().parse().map_err(|_| format!("invalid checksum output: {line:?}"))?;
    if !rest.is_empty() {
        return Err(format!("unexpected output after checksum: {rest:?}"));
    }
    Ok((Sample { elapsed, checksum }, peak?))
}

#[cfg(target_os = "linux")]
mod process_memory {
    use super::*;

    pub(super) const LABEL: &str = "peak RSS (VmHWM)";

    pub(super) fn peak_bytes(child: &Child) -> Result<u64, String> {
        // Linux procfs reports VmHWM in KiB for the current executable image.
        let path = format!("/proc/{}/status", child.id());
        let status = fs::read_to_string(&path).map_err(|e| format!("reading {path}: {e}"))?;
        let value = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))
            .and_then(|text| text.trim().strip_suffix(" kB"))
            .and_then(|kib| kib.trim().parse::<u64>().ok())
            .filter(|&kib| kib != 0)
            .ok_or_else(|| format!("invalid or unavailable VmHWM in {path}"))?;
        Ok(value * 1024)
    }
}

#[cfg(windows)]
mod process_memory {
    use super::*;
    use std::os::windows::io::AsRawHandle;

    pub(super) const LABEL: &str = "peak working set";

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut ProcessMemoryCounters, size: u32) -> i32;
    }

    pub(super) fn peak_bytes(child: &Child) -> Result<u64, String> {
        let size = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        let mut counters = ProcessMemoryCounters { cb: size, ..ProcessMemoryCounters::default() };
        if unsafe { K32GetProcessMemoryInfo(child.as_raw_handle(), &mut counters, size) } == 0 {
            return Err(format!("querying peak working set: {}", io::Error::last_os_error()));
        }
        if counters.peak_working_set_size == 0 {
            return Err("OS reported an empty peak working set".into());
        }
        Ok(counters.peak_working_set_size as u64)
    }
}

fn bench_reader(iterations: usize) -> Result<(), String> {
    let start = Instant::now();
    let mut forms = 0;
    for _ in 0..iterations {
        let mut diags = DiagnosticBag::new();
        let nodes = flisp_syntax::read_all(
            FileId(0), FLISP_KERNELS, &mut SymbolInterner::new(), &mut OriginTable::new(), &mut diags,
        );
        if diags.has_errors() {
            return Err("benchmark syntax construction failed for bench_kernels.fl".into());
        }
        forms += nodes.len();
        std::hint::black_box(nodes);
    }
    let seconds = start.elapsed().as_secs_f64();
    println!("  Syntax construction: {} bytes, {forms} forms, {:.3} ms", FLISP_KERNELS.len() * iterations, seconds * 1e3);
    Ok(())
}

fn bench_corpus(target: TargetTriple, iterations: usize) -> Result<(), String> {
    let search = ModuleSearchPaths::discover(None, &[]);
    let corpus: Vec<_> = ["std::buffer", "std::collections", "std::array", "std::json"]
        .into_iter()
        .map(|name| {
            let path = search.resolve(name)
                .ok_or_else(|| format!("compiler corpus: cannot find `{name}`; run with the Flisp standard library available"))?;
            let source = fs::read_to_string(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
            Ok::<_, String>((name, path, source))
        })
        .collect::<Result<_, _>>()?;
    let lines = corpus.iter().map(|(_, _, s)| s.lines().count()).sum::<usize>() * iterations;
    let start = Instant::now();
    let mut code_bytes = 0;
    for _ in 0..iterations {
        for (name, path, source) in &corpus {
            let art = compile_source(name, &path.to_string_lossy(), source, CompileOptions::for_target(target))
                .map_err(|e| format!("compiler corpus `{name}`: {e}"))?;
            if target == TargetTriple::Wasm32 {
                let image = flisp_codegen::emit_wasm(&art.ssa, &art.typed.type_defs, &art.syms, None)
                    .map_err(|e| format!("compiler corpus `{name}`: {e}"))?;
                code_bytes += image.len();
            } else {
                let image = JitModule::compile_runtime_image(
                    &art.ssa, Default::default(), &mut flisp_ir::NativeTypeTags::default(), Default::default(),
                ).map_err(|e| format!("compiler corpus `{name}`: {e}"))?;
                code_bytes += image.code.len();
            }
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "  Fixed compile corpus: {} builds, {lines} entry lines, {code_bytes} generated code bytes, {:.3} ms ({:.0} entry lines/s)",
        corpus.len() * iterations, seconds * 1e3, rate(lines as f64, seconds),
    );
    Ok(())
}

fn bench_objects(dir: &Path, definitions: usize, samples: usize) -> Result<(), String> {
    use std::fmt::Write;

    let mut library = "(module fixture (export step offset)\n(def offset I64 3)\n(defn step ((x I64)) I64 (+ (* x 2) offset))\n".to_owned();
    for i in 0..definitions {
        writeln!(library, "(defn private-{i} ((x I64)) I64 (if (< x 0) (+ (* x {i}) 5) (- x {i})))").unwrap();
    }
    library.push_str(")\n");
    let app = "(module app (import fixture) (def seed I64 (+ 4 offset)) (defn main () I64 (step seed)))";
    let source = [dir.join("source-dependency")];
    let compiled = [dir.join("compiled-dependency")];
    for root in [&source[0], &compiled[0]] {
        fs::create_dir(root).map_err(|e| format!("creating {}: {e}", root.display()))?;
    }
    let lib_path = source[0].join("fixture.fl");
    fs::write(&lib_path, &library).map_err(|e| format!("writing {}: {e}", lib_path.display()))?;
    let interface_path = compiled[0].join("fixture.fli");
    let app_path = dir.join("app.fl");
    let lib_path = lib_path.to_string_lossy();
    let app_path = app_path.to_string_lossy();
    println!("  Private object corpus: {definitions} unused dependency bodies, {} source bytes, {samples} paired samples per target",
        library.len());
    for target in [TargetTriple::LinuxX86_64, TargetTriple::LinuxAarch64, TargetTriple::WindowsX86_64, TargetTriple::Wasm32] {
        let options = CompileOptions::for_target(target);
        let mut interface = Vec::new();
        let dependency = build_object_from_source("fixture", &lib_path, &library, options, Some(&mut interface), false)?;
        fs::write(&interface_path, &interface)
            .map_err(|e| format!("writing {}: {e}", interface_path.display()))?;
        let paths = [source.as_slice(), compiled.as_slice()];
        let build_app = |i: usize| build_object_from_source("app", &app_path, app,
            CompileOptions { search_paths: paths[i], ..options }, None, false);
        let mut packages = [build_app(0)?, dependency];
        let expected = link_packages(&packages, target, "app::main")?;
        packages[0] = build_app(1)?;
        let warm_link = link_packages(&packages, target, "app::main")?;
        if warm_link.bytes != expected.bytes {
            return Err(format!("compiling against the interface changed the linked image for {target}"));
        }
        let mut compile = [Vec::with_capacity(samples), Vec::with_capacity(samples)];
        let mut link = Vec::with_capacity(samples * 2);
        for pair in 0..samples {
            let first = pair % 2;
            for i in [first, 1 - first] {
                let start = Instant::now();
                let package = build_app(i)?;
                compile[i].push(start.elapsed());
                packages[0] = package;
                let start = Instant::now();
                let image = link_packages(&packages, target, "app::main")?;
                link.push(start.elapsed());
                if image.bytes != expected.bytes {
                    return Err(format!("private object corpus produced inconsistent output for {target}"));
                }
            }
        }
        let median_ms = |samples: &mut Vec<Duration>| {
            samples.sort_unstable();
            let middle = samples.len() / 2;
            (samples[middle] + samples[(samples.len() - 1) / 2]).as_secs_f64() * 500.
        };
        let [source, compiled] = &mut compile;
        println!("    {target}: source {:.3} ms, interface {:.3} ms, link {:.3} ms (medians), {} interface bytes, {} output bytes",
            median_ms(source), median_ms(compiled), median_ms(&mut link), interface.len(), expected.bytes.len());
    }
    Ok(())
}

fn graph_workload(count: usize, chains: usize) -> (String, u64) {
    const CHAIN_LEN: usize = 64;
    // Exercise actual typed native allocation, barriers and safepoint roots,
    // not a Rust imitation of the mutator. See https://www.dacapobench.org/.
    let source = format!(r#"
        (data Chain Empty (Link U64 Chain))
        (defn chain-sum ((head Chain) (last U64) (left USize) (sum U64)) U64
          (match head
            (Empty (if (= left 0) sum (raise "chain ended before the expected value")))
            ((Link value rest)
             (if (and (> left 0) (= value last))
                 (chain-sum rest (- last 1) (- left 1) (+ sum value))
                 (raise "incorrect retained chain value")))))
        (defn main () U64
          (let* ((heads (make-buffer {chains}usize Empty))
                 (n {count}usize)
                 (batches (/ (+ n {extra}usize) {CHAIN_LEN}usize))
                 (live (if (< batches {chains}usize) batches {chains}usize)))
            (loop ((i 0usize) (slot 0usize) (length 0usize))
              (if (= i n) ()
                  (let ((tail (if (= length 0) Empty (buffer-ref heads slot))))
                    (buffer-set! heads slot (Link (as-u64 i) tail))
                    (if (= (+ length 1) {CHAIN_LEN}usize)
                        (recur (+ i 1) (if (= (+ slot 1) {chains}usize) 0usize (+ slot 1)) 0usize)
                        (recur (+ i 1) slot (+ length 1))))))
            (loop ((batch (- batches live)) (total 0u64))
              (if (= batch batches) total
                  (let* ((start (* batch {CHAIN_LEN}usize))
                         (full (+ start {CHAIN_LEN}usize))
                         (end (if (< full n) full n))
                         (head (buffer-ref heads (% batch {chains}usize))))
                    (recur (+ batch 1)
                      (chain-sum head (as-u64 (- end 1)) (- end start) total)))))))
    "#, extra = CHAIN_LEN - 1);
    let first = count.div_ceil(CHAIN_LEN).saturating_sub(chains) * CHAIN_LEN;
    let retained = (count - first) as u128;
    let checksum = (((first as u128 + count as u128) * retained - retained) / 2) as u64;
    (source, checksum)
}

fn bench_gc(target: TargetTriple, count: usize, chains: usize, nursery_bytes: usize) -> Result<(), String> {
    let (source, checksum) = graph_workload(count, chains);
    let options = CompileOptions::for_target(target);
    let artifact = compile_source("bench_gc", "bench_gc.fl", &source, options)
        .map_err(|e| format!("compiling graph benchmark: {e}"))?;
    let program = NativeProgram::compile(
        &artifact.ssa,
        artifact.syms,
        artifact.typed.type_defs,
        artifact.eval_instances,
        artifact.eval_type_functions,
        artifact.eval_protocol_defs,
        artifact.eval_protocol_impls,
        options.optimization,
    )?;
    let mut runtime = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig {
            nursery_bytes,
            major_gc_threshold_bytes: nursery_bytes,
            poison_freed: false,
            ..HeapConfig::default()
        },
        ..RuntimeConfig::default()
    });
    let start = Instant::now();
    let result = runtime.run_native_program(program).map_err(|e| format!("running graph benchmark: {e}"))?;
    let seconds = start.elapsed().as_secs_f64();
    if !matches!(result, Value::U64(value) if value == checksum) {
        return Err(format!("graph benchmark returned {result:?}, expected {checksum}"));
    }
    let stats = &runtime.heap.stats;
    if stats.total_allocs < count as u64 || stats.minor_collections + stats.major_collections == 0 {
        return Err("graph benchmark did not reach managed allocation and collection".into());
    }
    println!("  Flisp immutable graphs (load + build + verify): {:.3} ms ({:.2} M allocs/s), checksum={checksum}",
        seconds * 1e3, rate(stats.total_allocs as f64, seconds * 1e6));
    println!("    Allocation: {} objects, {} bytes", stats.total_allocs, stats.total_alloc_bytes);
    println!("    Peak managed live: {} bytes", stats.peak_live_bytes);
    print_pauses("Minor GC", stats.minor_pause_summary());
    print_pauses("Major GC", stats.major_pause_summary());
    Ok(())
}

fn print_pauses(kind: &str, p: PauseSummary) {
    if p.count == 0 {
        println!("    {kind}: no pauses recorded");
    } else {
        println!(
            "    {kind}: {} pauses, p50={:.1}us p95={:.1}us p99={:.1}us max={:.1}us",
            p.count, p.p50_ns as f64 / 1e3, p.p95_ns as f64 / 1e3, p.p99_ns as f64 / 1e3, p.max_ns as f64 / 1e3,
        );
    }
}

fn compile_oracle(compiler: &std::ffi::OsStr, dir: &Path, source: &Path) -> Result<Oracle, String> {
    let library = dir.join(if cfg!(windows) { "kernels.dll" } else { "kernels.so" });
    let flags: &[&str] = if cfg!(unix) { &["-shared", "-fPIC"] } else { &["-shared"] };
    compile_c(compiler, source, &library, flags)?;
    Oracle::open(&library)
}

fn compile_c(compiler: &std::ffi::OsStr, source: &Path, output: &Path, flags: &[&str]) -> Result<(), String> {
    let mut cmd = Command::new(compiler);
    cmd.args(["-O3", "-std=c11"]).args(flags).arg(source).arg("-o").arg(output);
    run_build(&mut cmd, &format!("C benchmark compiler `{}` (CC must be GCC- or Clang-compatible)", compiler.to_string_lossy()))
}

fn run_build(cmd: &mut Command, label: &str) -> Result<(), String> {
    let output = cmd.output().map_err(|e| format!("starting {label}: {e}"))?;
    if !output.status.success() {
        return Err(format!("{label} failed ({}):\n{}{}", output.status,
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr)));
    }
    Ok(())
}

struct Oracle(NonNull<c_void>);

impl Oracle {
    fn open(path: &Path) -> Result<Self, String> {
        loader::open(path).map(Self).map_err(|e| format!("loading C benchmark library {}: {e}", path.display()))
    }

    fn symbol(&self, name: &str) -> Result<*const c_void, String> {
        let symbol = CString::new(name).map_err(|e| e.to_string())?;
        loader::symbol(self.0, &symbol).map_err(|e| format!("loading C benchmark kernel `{name}`: {e}"))
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        loader::close(self.0);
    }
}

#[cfg(unix)]
mod loader {
    use super::*;
    use std::ffi::{c_char, c_int};
    use std::os::unix::ffi::OsStrExt;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    fn error() -> String {
        let error = unsafe { dlerror() };
        if error.is_null() {
            "dynamic loader returned a null address".into()
        } else {
            unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned()
        }
    }

    pub(super) fn open(path: &Path) -> Result<NonNull<c_void>, String> {
        let path = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        const RTLD_NOW: c_int = 2;
        NonNull::new(unsafe { dlopen(path.as_ptr(), RTLD_NOW) }).ok_or_else(error)
    }

    pub(super) fn symbol(handle: NonNull<c_void>, name: &CStr) -> Result<*const c_void, String> {
        let ptr = unsafe { dlsym(handle.as_ptr(), name.as_ptr()) };
        if ptr.is_null() { Err(error()) } else { Ok(ptr) }
    }

    pub(super) fn close(handle: NonNull<c_void>) {
        unsafe { dlclose(handle.as_ptr()) };
    }
}

#[cfg(windows)]
mod loader {
    use super::*;
    use std::ffi::c_char;
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(path: *const u16) -> *mut c_void;
        fn GetProcAddress(handle: *mut c_void, symbol: *const c_char) -> *const c_void;
        fn FreeLibrary(handle: *mut c_void) -> i32;
    }

    pub(super) fn open(path: &Path) -> Result<NonNull<c_void>, String> {
        let path: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        NonNull::new(unsafe { LoadLibraryW(path.as_ptr()) }).ok_or_else(|| io::Error::last_os_error().to_string())
    }

    pub(super) fn symbol(handle: NonNull<c_void>, name: &CStr) -> Result<*const c_void, String> {
        let ptr = unsafe { GetProcAddress(handle.as_ptr(), name.as_ptr()) };
        if ptr.is_null() { Err(io::Error::last_os_error().to_string()) } else { Ok(ptr) }
    }

    pub(super) fn close(handle: NonNull<c_void>) {
        unsafe { FreeLibrary(handle.as_ptr()) };
    }
}

const FLISP_KERNELS: &str = r#"
(module bench_kernels
  (export sum_u64 pipeline clamp byte_count Node record_sum scale_forward scale_backward)

  (defn sum_u64 ((xs (ReadSlice U64))) U64
    (let ((n (length xs)))
      (loop ((i 0) (acc 0))
        (if (< i n)
            (recur (+ i 1) (+ acc (ref xs i)))
            acc))))

  (defn apply-twice ((x U64) (f (Fn (U64) U64))) U64
    (f (f x)))
  (defn pipeline ((xs (ReadSlice U64))) U64
    (let ((n (length xs)))
      (loop ((i 0) (acc 0))
        (if (< i n)
            (recur (+ i 1) (+ acc (apply-twice (ref xs i) (fn ((v U64)) (+ (* v 2) 1)))))
            acc))))

  (def runtime-if
    (vau (test yes no) env Any
      (if (expect Bool (eval test env))
          (eval yes env)
          (eval no env))))
  (defn clamp-to-zero ((x I64)) I64
    (expect I64
      (operate runtime-if (capture-environment x) (< x 0) 0 x)))
  (defn clamp ((xs (ReadSlice U64))) U64
    (let ((n (length xs)))
      (loop ((i 0) (acc 0))
        (if (< i n)
            (recur (+ i 1) (+ acc (as-u64 (clamp-to-zero (- (as-i64 (ref xs i)) 500)))))
            acc))))

  (defn byte_count ((bs (ReadSlice U8)) (needle U8)) U64
    (let ((n (length bs)))
      (loop ((i 0) (cnt 0))
        (if (< i n)
            (recur (+ i 1) (if (= (ref bs i) needle) (+ cnt 1) cnt))
            cnt))))

  (record Node (value I64) (weight I64))
  (defn record_sum ((nodes (ReadSlice Node))) I64
    (let ((n (length nodes)))
      (loop ((i 0) (acc 0))
        (if (< i n)
            (let ((node (ref nodes i)))
              (recur (+ i 1) (+ acc (* (Node-value node) (Node-weight node)))))
            acc))))

  (defn scale_forward ((dst (Slice U64)) (src (ReadSlice U64))) Unit
    (let ((n (length src)))
      (loop ((i 0))
        (if (< i n)
            (begin
              (set! dst i (+ (* 3 (ref src i)) 1))
              (recur (+ i 1)))
            ()))))

  (defn scale_backward ((dst (Slice U64)) (src (ReadSlice U64))) Unit
    (loop ((i (length src)))
      (if (> i 0)
          (let ((j (- i 1)))
            (begin
              (set! dst j (+ (* 3 (ref src j)) 1))
              (recur j)))
          ())))
)
"#;

const C_KERNELS: &str = r#"
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

EXPORT uint64_t sum_u64(const uint64_t *xs, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc += xs[i];
    return acc;
}

static inline uint64_t step(uint64_t x) { return 2 * x + 1; }
static inline uint64_t apply_twice(uint64_t x, uint64_t (*f)(uint64_t)) { return f(f(x)); }

EXPORT uint64_t pipeline(const uint64_t *xs, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc += apply_twice(xs[i], step);
    return acc;
}

EXPORT uint64_t clamp(const uint64_t *xs, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        int64_t x = (int64_t)(xs[i] - UINT64_C(500));
        acc += (uint64_t)(x < 0 ? 0 : x);
    }
    return acc;
}

EXPORT uint64_t byte_count(const uint8_t *bs, size_t n, uint8_t needle) {
    uint64_t count = 0;
    for (size_t i = 0; i < n; ++i) count += bs[i] == needle;
    return count;
}

struct node {
#ifndef __wasm__
    uint64_t header, len; /* match the native x86-64 caller's layout */
#endif
    int64_t value, weight;
};
EXPORT int64_t record_sum(const struct node *const *nodes, size_t n) {
    int64_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc += nodes[i]->value * nodes[i]->weight;
    return acc;
}

/* No restrict: dst and src may overlap. The caller selects the safe direction. */
EXPORT void scale_forward(uint64_t *dst, size_t dst_len, const uint64_t *src, size_t n) {
    (void)dst_len; /* Caller guarantees dst_len >= n. */
    for (size_t i = 0; i < n; ++i) dst[i] = 3 * src[i] + 1;
}

EXPORT void scale_backward(uint64_t *dst, size_t dst_len, const uint64_t *src, size_t n) {
    (void)dst_len;
    for (size_t i = n; i > 0; --i) dst[i - 1] = 3 * src[i - 1] + 1;
}

#ifdef BENCH_FILE_SCAN
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    FILE *file = fopen("input.log", "rb");
    if (file == NULL || fseek(file, 0, SEEK_END) != 0) return EXIT_FAILURE;
    long length = ftell(file);
    if (length <= 0 || fseek(file, 0, SEEK_SET) != 0) return EXIT_FAILURE;
    size_t n = (size_t)length;
    uint8_t *bytes = malloc(n);
    if (bytes == NULL || fread(bytes, 1, n, file) != n || fclose(file) != 0) return EXIT_FAILURE;

    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) sum += bytes[i];
    uint64_t checksum = n + 257 * sum + 65537 * byte_count(bytes, n, '\n');
    free(bytes);
    if (printf("%" PRIu64 "\n", checksum) < 0 || fflush(stdout) != 0) return EXIT_FAILURE;
    (void)getchar(); /* Wait for the harness to read the process high-water mark. */
    return EXIT_SUCCESS;
}
#endif
"#;

#[cfg(any(target_os = "linux", windows))]
const FLISP_FILE_SCAN: &str = r#"
(import std::buffer)
(defn main () Unit
  (let ((bytes (buffer->read-slice (file-read-bytes "input.log"))))
    (println (+ (as-u64 (length bytes))
                (+ (* 257u64 (byte-sum bytes))
                   (* 65537u64 (byte-count bytes 10u8))))))
  (begin (read-line) ()))
"#;

#[cfg(all(test, target_arch = "x86_64", any(target_os = "linux", windows)))]
mod tests {
    use super::*;

    #[test]
    fn paired_samples_use_balanced_orders_and_exact_median_bounds() {
        for i in (0..26).step_by(2) {
            assert_eq!(first_in_pair(i) + first_in_pair(i + 1), 1);
        }
        let mut v = [2000.0, 8.0, 4.0, 5.0, 7.0, 3.0, 6.0, 2.0, 9.0, 0.0];
        assert_eq!(median(&mut v), 5.5);
        assert_eq!(median_interval(&v), Some((2.0, 9.0)));
        assert_eq!(median_interval(&v[..5]), None);
    }

    #[test]
    fn native_transform_matches_snapshot_semantics_with_guards() {
        let jit = compile_kernels(TargetTriple::host()).unwrap();
        let native = Kernels::bind(|name| jit.fn_ptr(name).map(|p| p.cast()).ok_or_else(|| name.to_owned())).unwrap();
        let n = 35;
        let iterations = 3;
        for (src, dst, kernel) in [(1, n + 2, native.scale_forward), (1, 1, native.scale_forward), (2, 1, native.scale_forward), (1, 2, native.scale_backward)] {
            let mut buf = vec![0; src.max(dst) + n + 1];
            let work = Work { n, iterations, pairs: 1, storage_bytes: std::mem::size_of_val(buf.as_slice()) };
            reset_transform(&mut buf);
            run_transform(&mut buf, n, src, dst, kernel);
            verify_transform(&buf, n, src, dst).unwrap();
            measure_transform(&mut buf, work, src, dst, kernel);
            let mut expected: Vec<_> = (1..=buf.len() as u64).collect();
            for _ in 0..iterations {
                expected.copy_within(src..src + n, dst);
                expected[dst..dst + n].iter_mut().for_each(|x| *x = scale_value(*x));
            }
            assert_eq!(buf, expected, "src={src} dst={dst}");
        }
    }
}
