use super::{
    C_KERNELS, FLISP_KERNELS, Sample, Work, bench_corpus, bench_objects, bench_reader,
    compare_paired, compile_c, graph_workload, print_pauses, rate, verify_hot_entries,
};
use crate::pipeline::{CompileOptions, compile_source};
use crate::workspace::Workspace;
use flisp_common::TargetTriple;
use flisp_gc::stats::PauseSummary;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

struct Kernel {
    export: &'static str,
    name: &'static str,
    items: usize,
    payload: usize,
}

pub(super) fn run(smoke: bool) -> Result<(), String> {
    let temp = Workspace::temporary("bench")?;
    let (n, record_count, iterations, pairs) = if smoke { (257, 131, 256, 4) } else { (1_000_003, 250_003, 5, 24) };
    let text = 4 * n + 3;
    let words = 2 * n + 3;
    let reductions = [
        Kernel { export: "bench_sum", name: "sum-u64", items: n, payload: n * 8 },
        Kernel { export: "bench_pipeline", name: "specialized callback pipeline", items: n, payload: n * 8 },
        Kernel { export: "bench_clamp", name: "specialized operative clamp", items: n, payload: n * 8 },
        Kernel { export: "bench_bytes", name: "byte scan (count newlines)", items: text, payload: text },
        Kernel { export: "bench_records", name: "record traversal (weighted sum)", items: record_count, payload: record_count * 16 },
    ];
    let transforms = [
        ("bench_disjoint", "transform (disjoint)", 1, n + 2),
        ("bench_inplace", "transform (in-place)", 1, 1),
        ("bench_left", "transform (shift left)", 2, 1),
        ("bench_right", "transform (shift right)", 1, 2),
    ];
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "clang".into());
    let mut flisp = format!("(module wasm_bench\n  (import bench_kernels)\n  {FLISP_SETUP}")
        .replace("$COUNT", &n.to_string()).replace("$TEXT", &text.to_string())
        .replace("$RECORDS", &record_count.to_string()).replace("$WORDS", &words.to_string());
    let mut c = format!("{C_KERNELS}\n#define N {n}u\n#define TEXT {text}u\n#define RECORDS {record_count}u\n#define WORDS {words}u\n{C_SETUP}");
    let mut exports = vec!["bench_init", "bench_reset", "bench_digest"];
    exports.extend(reductions.iter().map(|kernel| kernel.export));
    for (export, _, src, dst) in transforms {
        exports.push(export);
        let direction = if src < dst && dst - src < n { "backward" } else { "forward" };
        writeln!(flisp, "  (def {export}-src (subslice transform-read {src} {}))", src + n).unwrap();
        writeln!(flisp, "  (def {export}-dst (subslice transform-write {dst} {}))", dst + n).unwrap();
        writeln!(flisp, "  (defn {export} () Unit (scale_{direction} {export}-dst {export}-src))").unwrap();
        writeln!(c, "void {export}(void) {{ scale_{direction}(transform+{dst}, N, transform+{src}, N); }}").unwrap();
    }
    writeln!(flisp, "  (export {}))", exports.join(" ")).unwrap();
    let write = |name, bytes: &[u8]| {
        let path = temp.path.join(name);
        fs::write(&path, bytes).map_err(|error| format!("write `{}`: {error}", path.display()))?;
        Ok::<_, String>(path)
    };
    let c_source = write("bench.c", c.as_bytes())?;
    let mut flags = vec!["--target=wasm32-unknown-unknown", "-nostdlib", "-fno-builtin", "-Wl,--no-entry"];
    let export_flags: Vec<_> = exports.iter().map(|name| format!("-Wl,--export={name}")).collect();
    flags.extend(export_flags.iter().map(String::as_str));
    compile_c(&compiler, &c_source, &temp.path.join("c.wasm"), &flags)?;

    write("bench_kernels.fl", FLISP_KERNELS.as_bytes())?;
    let file = temp.path.join("wasm_bench.fl");
    let art = compile_source("wasm_bench", &file.to_string_lossy(), &flisp, CompileOptions::for_target(TargetTriple::Wasm32))?;
    let entries = exports.iter().copied().filter(|name| *name != "bench_init").map(|name| {
        art.ssa.functions.iter().find(|f| f.name == name && f.is_exported).map(|f| f.id)
            .ok_or_else(|| format!("missing Flisp benchmark export `{name}`"))
    }).collect::<Result<Vec<_>, _>>()?;
    verify_hot_entries(&art.ssa, entries)?;
    let image = flisp_codegen::emit_wasm(&art.ssa, &art.typed.type_defs, &art.syms, None)?;
    write("flisp.wasm", &image)?;

    let mut cmd = Command::new("node");
    // Benchmark the optimizing Wasm compiler, not dynamic transitions from
    // Liftoff during a sample. Both modules instantiate before the first timer.
    // https://v8.dev/blog/wasm-dynamic-tiering
    cmd.current_dir(&temp.path).args(["--no-liftoff", "-e", RUNNER, "--"])
        .args([n, text, record_count, iterations].map(|value| value.to_string()))
        .arg((0..pairs + 2).map(|i| if super::first_in_pair(i) == 0 { '0' } else { '1' }).collect::<String>());
    for (name, _, src, dst) in transforms {
        cmd.arg(format!("{name}:{src}:{dst}"));
    }
    let output = cmd.output().map_err(|error| format!("start Node.js WebAssembly benchmark: {error}"))?;
    if !output.status.success() {
        return Err(format!("WebAssembly benchmark failed: {}", String::from_utf8_lossy(&output.stderr)));
    }
    let report = std::str::from_utf8(&output.stdout).map_err(|error| format!("invalid benchmark output: {error}"))?;
    let mut lines = report.lines();
    let engine = lines.next().ok_or("missing WebAssembly benchmark engine version")?;
    println!("wasm32: Flisp vs {} -O3, V8 {engine}{}", compiler.to_string_lossy(), if smoke { " (smoke)" } else { "" });
    println!("Hot calls use preallocated input. Timings exclude compilation, input setup, and result checks.");
    let transform_kernels = transforms.into_iter().map(|(export, name, _, _)| Kernel { export, name, items: n, payload: words * 8 });
    for kernel in reductions.into_iter().chain(transform_kernels) {
        let bad = || format!("invalid WebAssembly timing sample for {}", kernel.export);
        let work = Work { n: kernel.items, iterations, pairs, storage_bytes: kernel.payload };
        compare_paired(kernel.name, work, "logical payload", |backend| {
            let line = lines.next().ok_or_else(bad)?;
            let mut fields = line.split_ascii_whitespace();
            if fields.next() != Some(kernel.export) || fields.next() != Some(if backend == 0 { "0" } else { "1" }) {
                return Err(bad());
            }
            let elapsed = Duration::from_nanos(fields.next().and_then(|field| field.parse().ok()).ok_or_else(bad)?);
            let checksum = fields.next().and_then(|field| field.parse().ok()).ok_or_else(bad)?;
            if fields.next().is_some() || elapsed.is_zero() { return Err(bad()); }
            Ok(Sample { elapsed, checksum })
        })?;
    }
    if lines.next().is_some() { return Err("unexpected extra WebAssembly timing samples".into()); }
    let (count, chains) = if smoke { (100_003, 8) } else { (2_000_003, 64) };
    bench_gc(&temp.path, count, chains)?;
    println!("\nCompiler and private-object workloads (no C comparison)");
    bench_reader(if smoke { 3 } else { 500 })?;
    bench_corpus(TargetTriple::Wasm32, if smoke { 1 } else { 8 })?;
    bench_objects(&temp.path, if smoke { 24 } else { 192 }, if smoke { 3 } else { 9 })
}

fn bench_gc(dir: &Path, count: usize, chains: usize) -> Result<(), String> {
    let (source, checksum) = graph_workload(count, chains);
    let module = dir.join("graph.wasm");
    let image = crate::pipeline::build_wasm_from_source(
        "bench_gc", "bench_gc.fl", &source, CompileOptions::for_target(TargetTriple::Wasm32), false,
    ).map_err(|e| format!("compiling WebAssembly graph benchmark: {e}"))?;
    fs::write(&module, image).map_err(|e| format!("write `{}`: {e}", module.display()))?;

    // Keep the paired workload out of the graph workload's GC and memory
    // observations by instantiating this module in a fresh process.
    let output = Command::new("node")
        .args(["--no-liftoff", "-e", GRAPH_RUNNER, "--"]).arg(&module)
        .arg(checksum.to_string()).output()
        .map_err(|e| format!("start Node.js WebAssembly graph benchmark: {e}"))?;
    if !output.status.success() {
        return Err(format!("WebAssembly graph benchmark failed: {}", String::from_utf8_lossy(&output.stderr)));
    }
    let samples = std::str::from_utf8(&output.stdout).map_err(|e| format!("invalid graph benchmark output: {e}"))?;
    let mut lines = samples.lines();
    let invalid = || "invalid WebAssembly graph benchmark sample".to_owned();
    let mut header = lines.next().ok_or_else(invalid)?.split_ascii_whitespace();
    let elapsed_ns: u64 = header.next().and_then(|n| n.parse().ok()).filter(|&n| n > 0).ok_or_else(invalid)?;
    let max_rss_kib: u64 = header.next().and_then(|n| n.parse().ok()).filter(|&n| n > 0).ok_or_else(invalid)?;
    if header.next().is_some() { return Err(invalid()); }
    let mut minor = Vec::new();
    let mut major = Vec::new();
    let mut other = Vec::new();
    for line in lines {
        let (kind, ns) = line.split_once(' ').ok_or_else(invalid)?;
        let durations = match kind {
            "minor" => &mut minor,
            "major" => &mut major,
            "other" => &mut other,
            _ => return Err(invalid()),
        };
        durations.push(ns.parse().map_err(|_| invalid())?);
    }
    println!("\nWebAssembly immutable graphs (build + verify; no C comparison): {:.3} ms ({:.2} M Link constructions/s), checksum={checksum}",
        elapsed_ns as f64 / 1e6, rate(count as f64, elapsed_ns as f64 / 1e3));
    println!("    Workload: {count} Link constructions, {chains} rotating roots (not engine allocation counters)");
    println!("    Peak resident process memory through verification: {max_rss_kib} KiB (includes Node, not peak managed bytes)");
    print_pauses("V8 minor GC", PauseSummary::from_samples(&minor));
    print_pauses("V8 major GC", PauseSummary::from_samples(&major));
    if !other.is_empty() { print_pauses("V8 other GC events", PauseSummary::from_samples(&other)); }
    Ok(())
}

// https://nodejs.org/api/perf_hooks.html#garbage-collection-gc-details
// https://nodejs.org/api/process.html#processresourceusage
const GRAPH_RUNNER: &str = r#"
const { readFileSync } = require('node:fs');
const { PerformanceObserver, performance, constants } = require('node:perf_hooks');
const { setImmediate: nextTurn } = require('node:timers/promises');
const { strictEqual } = require('node:assert');
const [image, expected] = process.argv.slice(1);
const { main } = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(image))).exports;
const events = [];
const collect = entries => { for (const entry of entries) events.push(entry); };
const observer = new PerformanceObserver(list => collect(list.getEntries()));
observer.observe({ entryTypes: ['gc'] });
async function measure() {
    const start = performance.now();
    const checksum = main();
    const end = performance.now();
    strictEqual(checksum, BigInt(expected));
    const { maxRSS } = process.resourceUsage();
    // Node queues native GC entries on its immediate queue, then dispatches
    // the buffered observer entries separately. Drain after the timed call.
    await nextTurn();
    await nextTurn();
    collect(observer.takeRecords());
    observer.disconnect();
    console.log(`${Math.round((end - start) * 1e6)} ${maxRSS}`);
    for (const entry of events) {
        if (entry.startTime < start || entry.startTime >= end) continue;
        const kind = entry.detail.kind;
        const name = kind === constants.NODE_PERFORMANCE_GC_MINOR ? 'minor'
            : kind === constants.NODE_PERFORMANCE_GC_MAJOR ? 'major' : 'other';
        console.log(`${name} ${Math.round(entry.duration * 1e6)}`);
    }
}
measure().catch(error => { console.error(error); process.exitCode = 1; });
"#;

const FLISP_SETUP: &str = r#"
  (def values (the (Buffer U64) (make-zeroed-buffer $COUNT)))
  (def bytes (the (Buffer U8) (make-zeroed-buffer $TEXT)))
  (def nodes (the (Buffer Node) (make-zeroed-buffer $RECORDS)))
  (def values-read (buffer->read-slice values))
  (def bytes-read (buffer->read-slice bytes))
  (def nodes-read (buffer->read-slice nodes))
  (def transform (the (Buffer U64) (make-zeroed-buffer $WORDS)))
  (def transform-read (buffer->read-slice transform))
  (def transform-write (buffer->slice transform))

  (defn bench_init ((seed U64)) Unit
    (loop ((i 0usize))
      (if (= i $COUNT) () (begin (buffer-set! values i (bit-and (+ (* (as-u64 i) 37) seed) 1023)) (recur (+ i 1)))))
    (loop ((i 0usize))
      (if (= i $TEXT) () (begin (buffer-set! bytes i (as-u8 (+ (* (as-u64 i) 13) seed))) (recur (+ i 1)))))
    (loop ((i 0usize))
      (if (= i $RECORDS) () (begin (buffer-set! nodes (- (- $RECORDS 1) i) (make-Node (- (as-i64 i) 11) (as-i64 (+ (% i 13) 1)))) (recur (+ i 1))))))

  (defn bench_sum () U64 (sum_u64 values-read))
  (defn bench_pipeline () U64 (pipeline values-read))
  (defn bench_clamp () U64 (clamp values-read))
  (defn bench_bytes () U64 (byte_count bytes-read 10u8))
  (defn bench_records () I64 (record_sum nodes-read))
  (defn bench_reset () Unit
    (loop ((i 0usize))
      (if (= i $WORDS) () (begin (buffer-set! transform i (+ (as-u64 i) 1)) (recur (+ i 1))))))
  (defn bench_digest () U64
    (loop ((i 0usize) (acc 0u64))
      (if (= i $WORDS) acc (recur (+ i 1) (+ (* acc 31) (buffer-ref transform i))))))
"#;

const C_SETUP: &str = r#"
static uint64_t numbers[N], transform[WORDS];
static uint8_t bytes[TEXT];
static struct node nodes[RECORDS];
static const struct node *refs[RECORDS];
void bench_init(uint64_t seed) {
    for (size_t i = 0; i < N; ++i) numbers[i] = (i*37 + seed) & 1023;
    for (size_t i = 0; i < TEXT; ++i) bytes[i] = (uint8_t)(i*13 + seed);
    for (size_t i = 0; i < RECORDS; ++i) {
        nodes[i].value = (int64_t)i - 11;
        nodes[i].weight = i % 13 + 1;
        refs[RECORDS-1-i] = &nodes[i];
    }
}
uint64_t bench_sum(void) { return sum_u64(numbers, N); }
uint64_t bench_pipeline(void) { return pipeline(numbers, N); }
uint64_t bench_clamp(void) { return clamp(numbers, N); }
uint64_t bench_bytes(void) { return byte_count(bytes, TEXT, 10); }
int64_t bench_records(void) { return record_sum(refs, RECORDS); }
void bench_reset(void) { for(size_t i=0; i<WORDS; ++i) transform[i]=i+1; }
uint64_t bench_digest(void) {
    uint64_t result=0;
    for (size_t i=0; i<WORDS; ++i) result=result*31+transform[i];
    return result;
}
"#;

const RUNNER: &str = r#"
const { readFileSync } = require('node:fs');
const assert = require('node:assert/strict');
const [n, text, recordCount, iterations] = process.argv.slice(1, 5).map(Number);
const order = Array.from(process.argv[5], Number);
const transforms = process.argv.slice(6).map(arg => {
    const [name, src, dst] = arg.split(':');
    return [name, Number(src), Number(dst)];
});
const engines = ['flisp.wasm', 'c.wasm'].map(file => {
    const mod = new WebAssembly.Module(readFileSync(file));
    const exports = new WebAssembly.Instance(mod).exports;
    exports.bench_init(11n);
    return exports;
});
const u64 = v => BigInt.asUintN(64, v);
let sum = 0n, pipeline = 0n, clamp = 0n, bytes = 0n, records = 0n;
for (let i = 0; i < n; ++i) {
    const x = (i * 37 + 11) & 1023;
    sum += BigInt(x);
    pipeline += BigInt(4 * x + 3);
    clamp += BigInt(Math.max(x - 500, 0));
}
for (let i = 0; i < text; ++i) if (((i * 13 + 11) & 255) === 10) ++bytes;
for (let i = 0; i < recordCount; ++i) records += BigInt((i - 11) * (i % 13 + 1));
const reduce = [['bench_sum', sum], ['bench_pipeline', pipeline], ['bench_clamp', clamp], ['bench_bytes', bytes], ['bench_records', records]];
const now = process.hrtime.bigint;
function pair(name, measure) {
    for (const first of order) {
        for (const i of [first, 1 - first]) {
            const [elapsed, result] = measure(engines[i]);
            console.log(`${name} ${i} ${elapsed} ${u64(result)}`);
        }
    }
}
console.log(process.versions.v8);
for (const [name, expected] of reduce) {
    for (const e of engines) assert.equal(e[name](), expected, name);
    pair(name, e => {
        const f = e[name];
        let acc = 0n;
        const start = now();
        for (let i = 0; i < iterations; ++i) acc += f();
        const elapsed = now() - start;
        assert.equal(acc, expected * BigInt(iterations), name);
        return [elapsed, acc];
    });
}
for (const [name, src, dst] of transforms) {
    // Snapshot semantics produces an independent oracle for both traversals.
    const words = BigUint64Array.from({ length: 2 * n + 3 }, (_, i) => BigInt(i + 1));
    for (let i = 0; i < iterations; ++i) {
        const snapshot = words.slice(src, src + n);
        for (let j = 0; j < n; ++j) words[dst + j] = snapshot[j] * 3n + 1n;
    }
    const expected = words.reduce((acc, word) => u64(acc * 31n + word), 0n);
    pair(name, e => {
        e.bench_reset();
        const f = e[name];
        const start = now();
        for (let i = 0; i < iterations; ++i) f();
        const elapsed = now() - start;
        const actual = u64(e.bench_digest());
        assert.equal(actual, expected, name);
        return [elapsed, actual];
    });
}
"#;
