use super::{first_in_pair, median, median_interval, print_pauses};
use crate::pipeline::{CompileOptions, compile_source};
use flisp_common::TargetTriple;
use flisp_gc::HeapConfig;
use flisp_ir::{IntWidth, Type};
use flisp_runtime::{NativeProgram, NativeRuntime, RuntimeConfig, Value};
use std::collections::HashMap;
use std::fmt::Write;
use std::hash::{BuildHasherDefault, DefaultHasher};
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

struct RustLane {
    name: &'static str,
    profile: fn(usize, &mut Payload<true>) -> u64,
    run: fn(usize, &mut Payload<false>) -> u64,
}

struct Application {
    name: &'static str,
    items: usize,
    original: &'static str,
    optimized: &'static str,
    strategy: &'static str,
    rust: &'static [RustLane],
}

fn applications(smoke: bool) -> [Application; 4] {
    let choose = |small, full| if smoke { small } else { full };
    [
        Application {
            name: "events", items: choose(4093, 65_537),
            original: include_str!("applications/events_original.fl"),
            optimized: include_str!("applications/events.fl"),
            strategy: "hash map of Hit records -> linked 32-hit chunks in one packed slab",
            rust: &[
                RustLane { name: "Rust HashMap", profile: events::<true>, run: events::<false> },
                RustLane { name: "Rust indexed Vec", profile: indexed_events::<true>, run: indexed_events::<false> },
            ],
        },
        Application {
            name: "telemetry", items: choose(1024, 16_384),
            original: include_str!("applications/telemetry_original.fl"),
            optimized: include_str!("applications/telemetry.fl"),
            strategy: "owned split fields -> decimal prefix scan, borrowed ranges and owned results",
            rust: &[
                RustLane { name: "Rust borrowed", profile: telemetry::<true, false>, run: telemetry::<false, false> },
                RustLane { name: "Rust owned split", profile: telemetry::<true, true>, run: telemetry::<false, true> },
            ],
        },
        Application {
            name: "inventory", items: choose(769, 8193),
            original: include_str!("applications/inventory_original.fl"),
            optimized: include_str!("applications/inventory.fl"),
            strategy: "binary tree -> persistent four-way records with cumulative leaves, retaining 64 snapshots",
            rust: &[
                RustLane { name: "Rust Option<Rc>", profile: inventory::<true>, run: inventory::<false> },
            ],
        },
        Application {
            name: "multicast", items: choose(2049, 32_771),
            original: include_str!("applications/multicast_original.fl"),
            optimized: include_str!("applications/multicast.fl"),
            strategy: "linked deliveries -> bounded LIFO ring sharing each Message across three queues",
            rust: &[
                RustLane { name: "Rust vectors", profile: multicast::<true>, run: multicast::<false> },
                RustLane { name: "Rust lists", profile: multicast_list::<true>, run: multicast_list::<false> },
            ],
        },
    ]
}

pub(super) fn run(target: TargetTriple, smoke: bool) -> Result<(), String> {
    let pairs = if smoke { 4 } else { 24 };
    let mut heap = HeapConfig { poison_freed: false, ..HeapConfig::default() };
    if smoke {
        heap.nursery_bytes = 128 * 1024;
        heap.major_gc_threshold_bytes = 256 * 1024;
    }
    println!("{target}: Flisp native applications vs safe Rust (CLI build, debug assertions={})", cfg!(debug_assertions));
    #[cfg(target_arch = "x86_64")]
    super::print_cpu();
    println!("  One untimed profile + one warmup per lane, then {pairs} balanced interleaved rounds{}.",
        if smoke { " (smoke; illustrative only)" } else { "" });
    println!("  Application changes, not compiler speedups. First Rust lane is the idiomatic oracle; others are controls.");
    println!("  Timed: loaded call through checksum return, including input generation, Rust drops and automatic GC.");
    println!("  Excludes compilation, image startup, verification, final forced GC and teardown. Separate persistent Flisp heaps.");
    println!("  Initial nursery={} B per semispace, major floor={} B. GC totals and peak occupancy cover timed runs only.",
        heap.nursery_bytes, heap.major_gc_threshold_bytes);
    println!("  Live probe: forced GC before final readout on the profile run. Occupancy can include unreclaimed garbage.");
    println!("  Rust model counts Rc/Box payloads and capacity growth (full new usable capacity), excluding Rc headers,");
    println!("  hash controls/slack and allocator overhead. Not actual allocator requests, managed bytes or RSS.");
    for app in applications(smoke) {
        measure(target, &app, pairs, &heap).map_err(|e| format!("{}: {e}", app.name))?;
    }
    Ok(())
}

fn compile(target: TargetTriple, name: &str, body: &str, items: &str) -> Result<NativeProgram, String> {
    let source = format!(r#"
        {body}
        (defn mix ((state U64) (value U64)) U64 (+ (* state 1664525u64) value))
        (defn checkpoint () Unit
          (if (= (args-count) 0usize) () (begin (gc-collect!) (println (gc-live-bytes)))))
        (defn reclaim () Unit (gc-collect!))
        (defn main () U64 (workload {items}))
    "#);
    let options = CompileOptions::for_target(target);
    let art = compile_source(name, &format!("{name}.fl"), &source, options)?;
    NativeProgram::compile(
        &art.ssa, art.syms, art.typed.type_defs, art.eval_instances,
        art.eval_type_functions,
        art.eval_protocol_defs, art.eval_protocol_impls, options.optimization,
    )
}

struct FlispLane {
    runtime: NativeRuntime,
    compile_ms: f64,
    live: u64,
}

impl FlispLane {
    fn load(target: TargetTriple, app: &Application, body: &str, heap: &HeapConfig, expected: u64) -> Result<Self, String> {
        let start = Instant::now();
        let program = compile(target, app.name, body, &format!("{}usize", app.items))?;
        let compile_ms = start.elapsed().as_secs_f64() * 1e3;
        let mut runtime = NativeRuntime::new(RuntimeConfig {
            heap: heap.clone(), argv: vec!["profile".into()], ..RuntimeConfig::default()
        });
        let value = runtime.run_native_program(program).map_err(|e| e.to_string())?;
        if !matches!(value, Value::U64(v) if v == expected) {
            return Err(format!("profile returned {value:?}, expected {expected:#018x}"));
        }
        let [line] = runtime.stdout.as_slice() else { return Err("expected one live-set reading".into()) };
        let live = line.trim().parse::<u64>().map_err(|e| format!("invalid live-set reading: {e}"))?;
        runtime.argv.clear();
        Ok(Self { runtime, compile_ms, live })
    }

    fn report(&mut self, original: bool, times: &[f64], rust_ms: f64) -> Result<(), String> {
        let s = &self.runtime.heap.stats;
        if s.total_allocs == 0 {
            return Err("workload did not reach managed allocation".into());
        }
        if original && s.minor_collections + s.major_collections == 0 {
            return Err("original workload did not reach automatic collection".into());
        }
        if s.minor_collections != s.minor_pauses_ns.len() as u64 || s.major_collections != s.major_pauses_ns.len() as u64 {
            return Err("GC pause sample capacity exceeded".into());
        }
        let runs = times.len() as f64;
        println!("    Source to image {:.3} ms; live probe {} B; timed peak occupancy {} B", self.compile_ms, self.live, s.peak_live_bytes);
        println!("    Managed/run (mean): {:.1} allocations, {:.1} bytes; {:.1} new remembered entries",
            s.total_allocs as f64 / runs, s.total_alloc_bytes as f64 / runs, s.write_barrier_hits as f64 / runs);
        let mut totals = (0, 0);
        for (id, &(count, bytes)) in s.by_type.iter().enumerate() {
            if count == 0 && bytes == 0 { continue; }
            totals.0 += count;
            totals.1 += bytes;
            let descriptor = self.runtime.heap.descriptor(flisp_ir::DescId(id as u32));
            println!("      {}: {:.1} allocations, {:.1} B/run", descriptor.name, count as f64 / runs, bytes as f64 / runs);
        }
        if totals != (s.total_allocs, s.total_alloc_bytes) {
            return Err(format!("descriptor totals {totals:?} disagree with managed allocation totals"));
        }
        println!("    Nursery evacuation/run (mean): {:.1} B survived, {:.1} B promoted (included in survived)",
            s.minor_survived_bytes as f64 / runs, s.promoted_bytes as f64 / runs);
        println!("    Nursery at end: {} B active capacity, {} B reserved across both semispaces",
            self.runtime.heap.nursery_capacity(), self.runtime.heap.nursery_reserved_bytes());
        println!("    Mean/run: {:.1} B pretenured, {:.1} mature buffer slots scanned",
            s.pretenured_bytes as f64 / runs, s.remembered_buffer_slots as f64 / runs);
        let minor = s.minor_pause_summary();
        let major = s.major_pause_summary();
        let wall_ms = times.iter().sum::<f64>() * 1e3;
        let pause_ms = (minor.total_ns + major.total_ns) as f64 / 1e6;
        let non_pause_ms = wall_ms - pause_ms;
        if non_pause_ms <= 0.0 {
            return Err(format!("recorded {pause_ms} ms of GC within only {wall_ms} ms of wall time"));
        }
        println!("    GC: {} minor + {} major collections; {pause_ms:.3} ms ({:.2}% of {wall_ms:.3} ms wall); {non_pause_ms:.3} ms non-pause",
            s.minor_collections, s.major_collections, 100.0 * pause_ms / wall_ms);
        println!("    Removing only measured pauses: {:.3}x throughput ceiling; non-pause time / Rust oracle wall = {:.3}x (totals)",
            wall_ms / non_pause_ms, non_pause_ms / rust_ms);
        print_pauses("Minor GC", minor);
        print_pauses("Major GC", major);
        let before = s.current_live_bytes;
        let start = Instant::now();
        self.runtime.call_named_0("reclaim", &Type::Unit).map_err(|e| e.to_string())?;
        let elapsed = start.elapsed();
        println!("    Post-window forced GC (excluded): {:.3} ms, occupancy {before} -> {} B",
            elapsed.as_secs_f64() * 1e3, self.runtime.heap.stats.current_live_bytes);
        Ok(())
    }
}

fn measure(target: TargetTriple, app: &Application, pairs: usize, heap: &HeapConfig) -> Result<(), String> {
    let n = app.items;
    let mut payloads = Vec::with_capacity(app.rust.len());
    let mut profile = |lane: &RustLane| {
        let mut payload = Payload::default();
        let value = (lane.profile)(n, &mut payload);
        payloads.push(payload);
        value
    };
    let expected = profile(&app.rust[0]);
    for lane in &app.rust[1..] {
        let value = profile(lane);
        if value != expected {
            return Err(format!("{} profile returned {value:#018x}, expected {expected:#018x}", lane.name));
        }
    }
    let mut flisp = [
        FlispLane::load(target, app, app.optimized, heap, expected).map_err(|e| format!("optimized: {e}"))?,
        FlispLane::load(target, app, app.original, heap, expected).map_err(|e| format!("original: {e}"))?,
    ];
    let lanes = flisp.len() + app.rust.len();
    let name = |i: usize| match i {
        0 => "Flisp optimized",
        1 => "Flisp original",
        _ => app.rust[i - 2].name,
    };
    let mut elapsed: Vec<_> = (0..lanes).map(|_| Vec::with_capacity(pairs)).collect();
    for round in 0..=pairs {
        let block = round.saturating_sub(1);
        let reverse = first_in_pair(block) != 0;
        for rank in 0..lanes {
            let position = if reverse { lanes - 1 - rank } else { rank };
            let i = (block / 2 + position) % lanes;
            let (checksum, seconds) = if let Some(lane) = flisp.get_mut(i) {
                let start = Instant::now();
                let result = lane.runtime.call_named_0("main", &Type::Int(IntWidth::U64));
                let seconds = start.elapsed().as_secs_f64();
                let Value::U64(v) = result.map_err(|e| format!("{}: {e}", name(i)))? else {
                    return Err(format!("{}: expected a U64 result", name(i)));
                };
                (v, seconds)
            } else {
                let run = app.rust[i - flisp.len()].run;
                let start = Instant::now();
                let v = black_box(run(black_box(n), &mut Payload::default()));
                (v, start.elapsed().as_secs_f64())
            };
            if checksum != expected {
                return Err(format!("{} run {round} returned {checksum:#018x}, expected {expected:#018x}", name(i)));
            }
            if seconds == 0.0 {
                return Err(format!("{} elapsed time below timer resolution", name(i)));
            }
            if round != 0 {
                elapsed[i].push(seconds);
            }
        }
        if round == 0 {
            for lane in &mut flisp {
                lane.runtime.heap.stats.start_window();
            }
        }
    }
    println!("\n{} ({n} items/run, checksum={expected:#018x}): {}", app.name, app.strategy);
    let mut ratios = Vec::with_capacity(pairs);
    for (i, times) in elapsed.iter().enumerate() {
        for (j, other) in elapsed.iter().enumerate().skip(i + 1) {
            ratios.clear();
            ratios.extend(other.iter().zip(times.iter()).map(|(other, own)| other / own));
            let speedup = median(&mut ratios);
            print!("  {} / {}: {speedup:.3}x median paired throughput", name(i), name(j));
            if let Some((lo, hi)) = median_interval(&ratios) {
                print!(" (95% median interval {lo:.3}–{hi:.3}x)");
            }
            println!(" (range {:.3}–{:.3}x)", ratios[0], ratios[pairs - 1]);
        }
    }
    let rust_ms = elapsed[flisp.len()].iter().sum::<f64>() * 1e3;
    for (i, times) in elapsed.iter_mut().enumerate() {
        let seconds = median(times);
        println!("  {}: {:.3} ms median, {:.2} M items/s", name(i), seconds * 1e3, n as f64 / (seconds * 1e6));
        if let Some(lane) = flisp.get_mut(i) {
            lane.report(i == 1, times, rust_ms).map_err(|e| format!("{}: {e}", name(i)))?;
        } else {
            let payload = &payloads[i - flisp.len()];
            println!("    Modeled payload/run: {} allocations, {} bytes", payload.requests, payload.bytes);
        }
        times.iter_mut().for_each(|x| *x = (*x - seconds).abs());
        println!("    MAD {:.3} ms", median(times) * 1e3);
    }
    Ok(())
}

#[derive(Default)]
struct Payload<const PROFILE: bool> {
    requests: usize,
    bytes: usize,
}

impl<const PROFILE: bool> Payload<PROFILE> {
    fn growth<T>(&mut self, old: usize, new: usize) {
        if PROFILE && new > old {
            self.requests += 1;
            self.bytes += new * size_of::<T>();
        }
    }

    fn push<T>(&mut self, vec: &mut Vec<T>, item: T) {
        let old = vec.capacity();
        vec.push(item);
        self.growth::<T>(old, vec.capacity());
    }

    fn shared<T>(&mut self, value: T) -> Rc<T> {
        self.growth::<T>(0, 1);
        Rc::new(value)
    }
}

fn mix(state: u64, value: u64) -> u64 {
    state.wrapping_mul(1_664_525).wrapping_add(value)
}

type Hits = Vec<(u64, u64)>;

fn sessions(mut digest: u64, user: u64, hits: &[(u64, u64)]) -> u64 {
    digest = mix(digest, user);
    let mut bytes = 0;
    let mut last = 0;
    for &(time, size) in hits {
        if bytes != 0 && time - last > 300 {
            digest = mix(digest, bytes);
            bytes = 0;
        }
        last = time;
        bytes += size;
    }
    mix(digest, bytes)
}

fn events<const P: bool>(n: usize, payload: &mut Payload<P>) -> u64 {
    let mut index = HashMap::<u64, Hits, BuildHasherDefault<DefaultHasher>>::default();
    let mut state = 17;
    for time in 0..n as u64 {
        state = mix(state, 1_013_904_223);
        let user = (state >> 32) & 255;
        let old = index.capacity();
        payload.push(index.entry(user).or_default(), (time, 64 + (state & 4095)));
        payload.growth::<(u64, Hits)>(old, index.capacity());
    }
    let mut digest = 0;
    for user in 0..256 {
        if let Some(hits) = index.get(&user) {
            digest = sessions(digest, user, hits);
        }
    }
    digest
}

fn indexed_events<const P: bool>(n: usize, payload: &mut Payload<P>) -> u64 {
    let mut index: Vec<_> = (0..256).map(|_| {
        let hits = Hits::with_capacity(8);
        payload.growth::<(u64, u64)>(0, hits.capacity());
        hits
    }).collect();
    payload.growth::<Hits>(0, index.capacity());
    let mut state = 17;
    for time in 0..n as u64 {
        state = mix(state, 1_013_904_223);
        let user = ((state >> 32) & 255) as usize;
        payload.push(&mut index[user], (time, 64 + (state & 4095)));
    }
    let mut digest = 0;
    for (user, hits) in index.iter().enumerate() {
        if !hits.is_empty() {
            digest = sessions(digest, user as u64, hits);
        }
    }
    digest
}

fn telemetry<const P: bool, const OWNED: bool>(n: usize, payload: &mut Payload<P>) -> u64 {
    type Reading = (u64, String, Vec<u8>);
    let mut batch = Vec::<Reading>::with_capacity(64);
    payload.growth::<Reading>(0, batch.capacity());
    let mut digest = 0;
    for i in 0..n {
        let suffix = if i % 3 == 0 { "|Boiler-A|010020FDFEff" } else { "|InfraRed|0912ae82C02104B0" };
        let mut line = String::with_capacity(suffix.len() + 20);
        write!(line, "{i}{suffix}").unwrap();
        payload.growth::<u8>(0, line.capacity());
        let owned;
        let [id, sensor, hex] = if OWNED {
            owned = line.split('|').map(str::to_owned).collect::<Vec<_>>();
            if P {
                payload.growth::<String>(0, owned.capacity());
                for field in &owned {
                    payload.growth::<u8>(0, field.capacity());
                }
            }
            [owned[0].as_str(), owned[1].as_str(), owned[2].as_str()]
        } else {
            let mut fields = line.split('|');
            [fields.next().unwrap(), fields.next().unwrap(), fields.next().unwrap()]
        };
        let id = id.parse::<u64>().unwrap();
        let sensor = sensor.to_ascii_lowercase();
        let data: Vec<_> = (0..hex.len()).step_by(2)
            .map(|j| u8::from_str_radix(&hex[j..j + 2], 16).unwrap()).collect();
        payload.growth::<u8>(0, sensor.capacity());
        payload.growth::<u8>(0, data.capacity());
        batch.push((id, sensor, data));
        if batch.len() == 64 || i + 1 == n {
            for (id, name, data) in batch.drain(..) {
                digest = mix(digest, id);
                for b in name.bytes().chain(data) {
                    digest = mix(digest, b.into());
                }
            }
        }
    }
    digest
}

type Tree = Option<Rc<Branch>>;
struct Branch {
    units: u64,
    left: Tree,
    right: Tree,
}

fn total(tree: &Tree) -> u64 {
    tree.as_ref().map_or(0, |node| node.units)
}

fn receive<const P: bool>(tree: &Tree, span: usize, sku: usize, amount: u64, payload: &mut Payload<P>) -> Tree {
    let half = span / 2;
    let (left, right) = tree.as_ref().map_or((&None, &None), |node| (&node.left, &node.right));
    let (left, right) = if half == 0 {
        (None, None)
    } else if sku < half {
        (receive(left, half, sku, amount, payload), right.clone())
    } else {
        (left.clone(), receive(right, half, sku - half, amount, payload))
    };
    Some(payload.shared(Branch { units: total(tree) + amount, left, right }))
}

fn prefix(tree: &Tree, span: usize, end: usize) -> u64 {
    let Some(node) = tree else { return 0 };
    let half = span / 2;
    if end == 0 {
        0
    } else if end == span {
        node.units
    } else if end <= half {
        prefix(&node.left, half, end)
    } else {
        total(&node.left) + prefix(&node.right, half, end - half)
    }
}

fn inventory<const P: bool>(n: usize, payload: &mut Payload<P>) -> u64 {
    let mut versions = vec![None; 64];
    payload.growth::<Tree>(0, versions.capacity());
    let mut digest = 0;
    for i in 0..n {
        let sku = (739 * i + 29) % 1024;
        versions[i % 64] = receive(&versions[(i + 63) % 64], 1024, sku, 1 + (i % 31) as u64, payload);
        digest = mix(digest, prefix(&versions[(i + 19) % 64], 1024, (i * 83) % 1025));
    }
    versions.iter().fold(digest, |acc, tree| mix(acc, total(tree)))
}

type Message = Rc<(u64, u64)>;

fn deliveries<const P: bool, Q: Default>(
    n: usize, payload: &mut Payload<P>,
    push: impl Fn(&mut Q, Message, &mut Payload<P>), flush: impl Fn(&mut Q, u64) -> u64,
) -> u64 {
    let mut queues: Vec<_> = (0..64).map(|_| Q::default()).collect();
    payload.growth::<Q>(0, queues.capacity());
    let mut state = 19;
    let mut digest = 0;
    for i in 0..n {
        state = mix(state, i as u64);
        let slot = ((state >> 32) & 63) as usize;
        let message = payload.shared((i as u64, state));
        push(&mut queues[slot], message.clone(), payload);
        push(&mut queues[(slot + 13) % 64], message.clone(), payload);
        push(&mut queues[(slot + 39) % 64], message, payload);
        if i % 4 == 3 {
            let slot = (i / 4) % 64;
            digest = flush(&mut queues[slot], mix(digest, slot as u64));
        }
    }
    for (slot, queue) in queues.iter_mut().enumerate() {
        digest = flush(queue, mix(digest, slot as u64));
    }
    digest
}

fn multicast<const P: bool>(n: usize, payload: &mut Payload<P>) -> u64 {
    deliveries(n, payload,
        |queue: &mut Vec<Message>, message, p| p.push(queue, message),
        |queue, digest| queue.drain(..).rev().fold(digest, |acc, message| mix(mix(acc, message.0), message.1)),
    )
}

fn multicast_list<const P: bool>(n: usize, payload: &mut Payload<P>) -> u64 {
    struct Node {
        message: Message,
        next: Option<Box<Node>>,
    }
    deliveries(n, payload,
        |queue: &mut Option<Box<Node>>, message, p| {
            p.growth::<Node>(0, 1);
            *queue = Some(Box::new(Node { message, next: queue.take() }));
        },
        |queue, mut digest| {
            while let Some(node) = queue.take() {
                *queue = node.next;
                digest = mix(mix(digest, node.message.0), node.message.1);
            }
            digest
        },
    )
}

#[cfg(all(test, any(
    all(target_arch = "x86_64", any(target_os = "linux", windows)),
    all(target_arch = "aarch64", target_os = "linux")
)))]
mod tests {
    use super::*;

    #[test]
    fn packed_sessions_reject_unrepresentable_timestamps_before_allocating() {
        let source = include_str!("applications/events.fl");
        let program = compile(TargetTriple::host(), "events", source, "2251799813685249usize").unwrap();
        let mut rt = NativeRuntime::new(RuntimeConfig::default());
        let result = rt.run_native_program(program);
        assert!(matches!(&result, Err(flisp_runtime::RuntimeError::UserRaised(message))
            if message.contains("OverflowError: event time exceeds 51 bits")), "{result:?}");
        assert_eq!(rt.heap.stats.type_stats(flisp_gc::BuiltInDescs::BUF_U64).0, 0);
    }

    #[test]
    fn packed_sessions_span_multiple_chunks() {
        let n = 256 * 128 + 1;
        let expected = events(n, &mut Payload::<false>::default());
        let program = compile(TargetTriple::host(), "events", include_str!("applications/events.fl"), &format!("{n}usize")).unwrap();
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { nursery_bytes: 128 * 1024, poison_freed: true, ..HeapConfig::default() },
            argv: vec!["profile".into()], ..RuntimeConfig::default()
        });
        let result = rt.run_native_program(program).unwrap();
        assert!(matches!(result, Value::U64(v) if v == expected), "{result:?}, expected {expected:#018x}");
    }

    #[test]
    fn application_edges_match_idiomatic_rust() {
        let sizes = [0, 1, 3, 4, 63, 64, 65, 255, 256, 257, 1024, 1025, 2049];
        for app in applications(true) {
            let oracle = sizes.map(|n| (app.rust[0].run)(n, &mut Payload::default()));
            let empty = if app.name == "multicast" { (0..64).fold(0, mix) } else { 0 };
            assert_eq!(oracle[0], empty, "{} empty readout", app.name);
            for lane in app.rust {
                for (n, expected) in sizes.into_iter().zip(oracle) {
                    assert_eq!((lane.profile)(n, &mut Payload::default()), expected, "{} profile n={n}", lane.name);
                    assert_eq!((lane.run)(n, &mut Payload::default()), expected, "{} n={n}", lane.name);
                }
            }
            for (label, body) in [("original", app.original), ("optimized", app.optimized)] {
                let program = compile(TargetTriple::host(), app.name, body, "(args-count)").unwrap();
                let mut rt = NativeRuntime::new(RuntimeConfig {
                    heap: HeapConfig { nursery_bytes: 128 * 1024, poison_freed: true, ..HeapConfig::default() },
                    ..RuntimeConfig::default()
                });
                let first = rt.run_native_program(program).unwrap();
                assert!(matches!(first, Value::U64(v) if v == empty), "{} {label} n=0: {first:?}", app.name);
                for (n, expected) in sizes.into_iter().zip(oracle).skip(1) {
                    rt.argv.resize(n, String::new());
                    rt.heap.config.stress_gc = n == 65;
                    let result = rt.call_named_0("main", &Type::Int(IntWidth::U64)).unwrap();
                    assert!(matches!(result, Value::U64(v) if v == expected),
                        "{} {label} n={n}: {result:?}, expected {expected:#018x}", app.name);
                }
            }
        }
    }
}
