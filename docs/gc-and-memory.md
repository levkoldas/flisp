# Garbage Collection and Memory Model

Flisp combines **precise generational Sticky-Immix collection**, **scoped non-GC scratch regions**, and **isolated per-worker heaps** so numerical kernels and concurrent workloads avoid GC pauses, write-barrier overhead, and cross-thread synchronization.

## Memory Spaces

Each isolate owns a private heap with a single mutator thread. Collection stops only that isolate at compiler-emitted safepoints; parallel worker isolates keep executing independently on their own heaps.

| Space | Allocation & Collection Strategy |
| --- | --- |
| **Nursery** | Bump-pointer allocation for small short-lived objects. Minor collections evacuate live young objects reachable from roots and remembered old-to-young entries. |
| **Mature Space (Immix)** | Mark-region collector organized into **32 KB blocks** subdivided into **256 lines of 128 bytes** with out-of-line `line_marks` metadata (Blackburn & McKinley, PLDI 2008). Bump-allocates into contiguous unmarked line holes, allocates demand-driven overflow blocks for medium objects, and runs opportunistic evacuation/compaction on fragmented blocks during major collections. |
| **Large-Object Space (LOS)** | Individually managed non-moving allocations for large buffers and oversized objects so bulky payloads are never copied. Descriptors skip pointer-free byte/number payloads completely. |
| **Scoped Scratch Arena** | Stack-disciplined O(1) bump arena (`with-scratch`) for pointer-free temporary data, completely invisible to GC tracing and reclaimed immediately on scope exit or unwinding. |
| **Non-GC Runtime Storage** | Executable code, layout descriptors, root maps, scheduler/stack metadata, and reference-counted immutable `FrozenBuffer` backing blocks shared across isolates. |

---

## Hosted vs. Standalone vs. WasmGC Collectors

Flisp ships three collector implementations tailored to each execution environment while preserving identical language semantics:

### 1. Hosted Native Runtime (`flisp-gc`)

Used by `flisp run`, `flisp repl`, `flisp test` (hosted), and `flisp bundle`:
- **Copying Semi-Space Nursery** (`nursery.rs`): O(1) bump-pointer allocation. Strings and native aggregates initialize their payloads directly; zero-initialized buffers still start cleared. Minor GC scans references in place and skips pointer-free leaves, including scalar `Any` boxes. A compact address filter can rule out identity-hash lookups during copying. A possible match still requires an exact address match; a hash never keeps an object alive. It uses [survivor bytes by age](https://github.com/openjdk/jdk/blob/master/src/hotspot/share/gc/shared/ageTable.cpp) to lower the next promotion threshold when survivors occupy over half a semispace. The configured age remains the ceiling. The default nursery starts at 2 MiB per semispace. Growth requires two consecutive collections at least seven-eighths full that each retain more than one-eighth of capacity. At the next near-full collection the target scales with retained bytes, at most doubling to a ceiling of 8 MiB. Three quiet collections can trigger shrinkage. Only the destination space is resized before copying, so the total reserved across both spaces can differ from twice the active capacity. Nondefault sizes stay fixed; a full nursery with high survival can instead promote older cohorts sooner.
- **Hosted aggregates**: Records store a header and field words; variants also carry an explicit tag before the fields. Up to 22 fields, a marker above the pointer mask encodes the field count in the header. Larger shapes share masks within one isolate. A transfer reconstructs the shape in the destination heap rather than copying a local index. Neither representation interns constructors or changes reference identity.
- **Allocation and promotion**: Hosted x86-64 and AArch64 code can reserve space for up to three consecutive small constructors at once, without moving any other operations. A failed reservation uses the ordinary rooted allocator. References needed only on the slow path can stay in registers until that branch and are reloaded after a moving collection. Profiling always uses the source-attributed path; stress mode still collects before each allocation. Outside those modes, sampled constructor sites can allocate directly in mature space after two cohorts with at least eight observations each and at least 75% promotion. Each cohort retains at most 16 sampled references without keeping the objects alive. Nursery probes continue; low survival, inactivity, frequent major collections or a major reclaiming more than half the measured occupancy can withdraw that decision.
- **Immix Mature Space** (`immix.rs`): 32 KB blocks × 128-byte lines, exact object-extent line marking (no wasted conservative guard line), hole-recycling bump allocator, overflow blocks, and opportunistic defragmentation/evacuation.
- **Hosted major tracing**: Nursery and Immix objects use side bitmaps, so marking a shared object again need not read its header. An address index suggests the owning Immix block; the collector checks the exact bounds and falls back to the sorted block table on collisions. Large objects retain their header marks. Weak references, identity hashes and pretenuring samples use the same liveness decisions. Dense blocks with too few free bytes for evacuation skip the fragmentation count, but any whole free lines remain available for reuse.
- **Ephemeron Tracing**: Hayes (1997) ephemeron collection for cyclic captured continuation structures.
- **Diagnostics & Stress Modes**: `--stress-gc` triggers collection at every eligible allocation; `--profile-alloc` reports allocations by type and source site; `GcStats` tracks allocation rate, survival, promotion, peak managed occupancy (including garbage not yet reclaimed), and pause-time percentiles (`p50`/`p95`/`p99`/`max`).

### 2. Embedded Zero-Libc Native Runtimes (`x86_64-linux`, `x86_64-windows`, `aarch64-linux`)

Used by `flisp build` and `flisp link` standalone executables:
- **Lock-Free Per-Isolate TLS Sticky-Immix GC**: Each isolate keeps its allocator cursor, limit, nursery/mature state, and globals in hardware thread-local storage (`fs:` on Linux x86-64, Win32 `TlsAlloc`/`gs:` on Windows x86-64, `tpidr_el0` on Linux AArch64).
- **Sticky Generational Minor + Major Mark-Region Cycles**: Out-of-line mark bitmaps, remembered-set write barriers for old-to-young stores, mark-stack overflow gray-rescan (bounded auxiliary memory, never drops live graphs under deep chains), forwarding pointers, and opportunistic compaction.
- **Bitmap-Precise Tracing**: Every record, sum, and closure descriptor stores a multi-word pointer bitmap (1 word per 64 fields), ensuring scalars are never mistaken for pointers and references past slot 63 remain live across collections.
- **GC-Stable Identity Hashing**: `IdentityHash` caches a lazily generated hash in the object header (tagged with `GC_MAGIC_HI` = `"FLIX"`), surviving arbitrary relocations without exposing raw addresses.
- **Automatic Worker Reclamation**: When an OS-thread isolate finishes, its private arenas, large-object allocations, and JIT eval segments are reclaimed cleanly.

### 3. WebAssembly GC (`wasm32`)

Used by `flisp build --target wasm32` and `flisp link --target wasm32`:
- Maps Flisp records, sums, arrays, buffers, views, cells, `BigInt`, and closures directly onto native WasmGC `struct` and `array` heap types (`struct.new`, `array.new`, `ref.cast`), delegating collection to the host engine (e.g., V8).
- `IdentityHash` uses a host `WeakMap` table; `gc-live-bytes` tracks live allocation telemetry; `FrozenBuffer` and cross-worker messages use structured binary transfer across `node:worker_threads`.

---

## Precise Roots, Write Barriers, and Allocation-Free Loops

- **Precise Safepoint Root Maps**: The compiler emits exact root liveness metadata at every allocation and call safepoint (including inside saved continuations and parked tasks). References used only to initialize a hosted constructor are rooted by its slow path. Calls proved not to collect, capture or raise do not require a shadow frame on their own. Interior slice pointers are recomputed from their traced owner and offset.
- **Hosted remembered buffers**: A store can report the backing slot, including through an offset slice. Minor collection narrows the dirty range to 16-slot cards containing surviving young edges. Large buffers track cards through their last slot when the side table has space. For tracked reference buffers, `slice-fill!` with a young value marks just the cards touched by the destination. `slice-copy!` skips clean cards of a tracked old source, even when the two windows start at different offsets. It checks the copied destination for young references where source cards might be dirty. Overlapping copies are safe because these writes never clear existing marks. The next minor collection removes stale marks and can relocate a repeated reference once per full card, updating every alias. Small or newly allocated old buffers, invalid slot addresses and exhausted card storage can require a full scan. Compaction transfers remembered ranges to the moved owner. Major marking always visits all references.
- **Selective Write Barriers**: Stores to primitive fields and packed numeric buffers emit plain machine stores with no write barrier. Reference stores into potentially mature objects emit a generational remembered-set barrier unless escape/lifetime analysis proves it redundant. Hosted code filters young owners and already remembered record fields before calling the collector. Functions with an allocation window can skip repeated barriers within the last fully covered 16-slot card, even through offset slices. Every collection invalidates that shortcut.
- **Allocation-Free Leaf Kernels**: Loops over `ReadSlice`/`Slice` of primitive types keep all state in registers and execute with zero allocations, zero safepoints, and zero GC interaction.

---

## Scoped Scratch Storage (`with-scratch`)

For deterministic, zero-GC temporary buffers (such as prefix sums, staging buffers, or per-frame scratchpads), `with-scratch` allocates pointer-free storage from the isolate's stack-disciplined `ScratchArena` (8 MiB / 256 nested scopes in standalone runtimes):

```lisp
(defn scratch-prefix-sum ((n USize)) U64
  (with-scratch (tmp U64 n)
    (loop ((i 0))
      (if (< i n)
          (begin
            (scratch-set! tmp i (+ (as-u64 i) 1u64))
            (recur (+ i 1)))
          ()))
    (loop ((i 0) (acc 0u64))
      (if (< i n)
          (recur (+ i 1) (+ acc (scratch-ref tmp i)))
          acc))))
```

- The region identifier is part of `tmp`'s static type (`(ScratchSlice R U64)`).
- The type checker (and post-monomorphization verifier) statically rejects returning a scratch slice, boxing it as `Any`, capturing it in an escaping closure or `CaptureEnv`, storing it in a cell/buffer, or sending it to another isolate.
- `with-scratch` installs a protected extent so continuations cannot suspend or escape across the scratch boundary; storage resets in O(1) on both normal return and exception unwinding.

---

## Cross-Isolate Memory Sharing and Transfer

- **No Shared Mutable Heap**: Ordinary managed references never cross isolate boundaries, keeping synchronization completely out of normal loads, stores, and GC cycles.
- **Cheney BFS Deep-Graph Transfer**: Sending an immutable sendable value through a channel or returning it from `spawn-isolate` serializes/copies the reachable graph into a self-contained transfer slab (`SLAB`) using Cheney BFS, preserving internal sharing (DAGs) while rejecting any embedded `Cell`, mutable `Buffer`, non-sendable closure, `Continuation`, or `Environment`.
- **Zero-Copy Immutable Buffers**: A pointer-free `(FrozenBuffer T)` shares its immutable backing storage across isolates via reference-counted ownership with zero element copying.
