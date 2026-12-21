# Flisp

**A statically typed, ahead-of-time compiled, Kernel-inspired Lisp with row-polymorphic effects, Sticky-Immix GC, and zero-dependency native & WebAssembly GC backends.**

Flisp combines the metaprogramming power of Lisp and [Kernel](https://web.cs.wpi.edu/~jshutt/kernel.html) (hygienic macros, explicit runtime `vau` operatives, first-class environments, multi-shot delimited continuations, and `eval`) with static types, monomorphized protocols, effect polymorphism, and a standalone Rust compiler that emits native x86-64, AArch64, and WebAssembly GC executables with **zero external crate dependencies** and **no LLVM build/runtime dependency**.

---

## Why Flisp? How It Differs from Other Lisps

Most Lisps force a trade-off between expressive dynamic semantics and predictable, C-class native performance. Flisp separates static, analyzable code from dynamic metaprogramming at explicit boundaries so you only pay for what you use:

| Capability | Traditional Lisps (CL / Scheme / Clojure) | Flisp |
| --- | --- | --- |
| **Types & Memory Layout** | Dynamically typed / boxed values by default, optional type hints | Statically typed with local bidirectional inference, unboxed scalars, packed `(Array T N)` / `(Buffer T)`, and monomorphized generics — `Any` is an explicit `box`/`try-cast`/`expect` boundary. |
| **Effects** | Untracked side effects | Row-polymorphic algebraic effects (`Pure`, `Read`, `Write`, `Alloc`, `Io`, `Raise`, `Capture`, `Suspend`) with Simple-sub directional subtyping. Effects drive direct vs. CPS lowering and loop optimization. |
| **Operatives & `eval`** | Either absent (Scheme/CL macros are compile-time only) or interpreted (Kernel) | Hygienic compile-time `defmacro` **plus** first-class Kernel `vau` operatives, `capture-environment`, and compiled `eval` — with Kraken-style partial evaluation that eliminates statically known operatives completely. |
| **Continuations** | Global stack copying or all-CPS overhead | **Selective CPS**: only `Capture`-capable paths pay for continuation closures; direct-style loops stay unboxed and register-allocated. Supports multi-shot delimited continuations (`with-delimiter`/`call/cc`) and LCA `with-extent` hooks. |
| **Protocols & Type-Level Programming** | Runtime method tables / dynamic dispatch | `defprotocol`/`defimpl` resolved at monomorphization time (zero vtables) + compile-time `deftype` type functions. |
| **Concurrency & Memory Safety** | Shared mutable heap + stop-the-world GC pauses | Isolated per-worker heaps, static + dynamic sendability checks, Cheney BFS deep-graph transfer, zero-copy `FrozenBuffer` sharing, and structured `with-task-scope` concurrency. |
| **Scratch Allocation** | All temporary buffers hit the GC | Region-typed `with-scratch` arenas: pointer-free temporary slices statically proven never to escape, box, or cross tasks, reclaimed in O(1) with zero GC involvement. |
| **Toolchain** | Depends on C/LLVM toolchains or JVM/runtime VMs | Single self-contained Rust workspace (10 crates, **0 third-party dependencies**) emitting ELF64, PE32+, and WasmGC binaries directly with embedded zero-libc runtimes. |

---

## Design Decisions

- **Flisp owns its [ABI and foreign-call conventions](docs/compiler.md#private-abi-and-binary-formats).** Optimize generated machine code without requiring compatibility with C or any other external ABI. Only calls that cross a platform boundary must follow that platform’s rules. A general-purpose C FFI is deliberately out of scope.
- **Build the [library and tooling ecosystem](docs/concurrency-and-stdlib.md#ecosystem-policy) in Flisp.** Implement functionality directly in Flisp rather than binding to, vendoring, or linking against existing C libraries. When a library needs a capability the language lacks, improve Flisp instead of outsourcing the implementation.

---

## What the Compiler Does

Flisp compiles every source file, REPL entry, and runtime `eval` form through one end-to-end optimizing pipeline:

```text
  .fl source / .fli interfaces
        │
        ▼
  1. Read & Hygienic Expand     Scope-set BindingStore, sandboxed macro evaluator
        │
        ▼
  2. Type & Effect Elaboration  Bidirectional inference, Simple-sub effect rows,
        │                       deftype reduction, protocol coherence, Maranget match
        ▼
  3. Monomorphization           Demand-driven specialization, direct protocol calls,
        │                       post-mono sendability & scratch-escape checks
        ▼
  4. Selective CPS Lowering     Direct style for non-Capture code; resumable CPS only
        │                       where delimited continuations require it
        ▼
  5. Partial Evaluation         Kraken-style elimination of known vau/operate/eval
        │                       sites and higher-order callback specialization
        ▼
  6. SSA Optimization           SCCP, GVN, LICM, SROA, inlining, bounds-check
        │                       elimination (BCE), costed unrolling, SIMD planning,
        │                       interprocedural effect refinement, DCE
        ▼
  7. Native / WasmGC Codegen    Loop-aware linear-scan regalloc, loop rotation,
     & Private Linking          AVX-512 / AVX2 / SSE2 / NEON / Wasm v128 SIMD, DWARF v4 & Win64 SEH,
                                .flpkg/.fli separate compilation & link-time GC
```

- **Vectorized Allocation-Free Kernels**: Counted loops over `(ReadSlice T)` / `(Slice T)` undergo bounds-check elimination, effect refinement, and SIMD lowering (AVX-512 and AVX2 with an SSE2 baseline on x86-64, 4×-unrolled NEON on AArch64, `v128` on WasmGC) for eligible reductions, scans, and affine transforms.
- **Private calls**: Known nonescaping closures can pass their captures directly. Native calls use up to eight argument words in registers on Linux x86-64, six on Windows x86-64, and twelve on AArch64. WasmGC specializes typed calls and shares adapters.
- **Separate Compilation & Private Linking**: `flisp compile` emits SHA-256-verified `.flpkg` objects and `.fli` compiler interfaces (including exported `deftype` functions and concrete `defimpl`s). `flisp link` combines `.flpkg` files in any order without reading sources, performing transitive layout-contract verification and link-time dead-code elimination.
- **Compiled Runtime `eval`**: Dynamic `eval` invokes the full optimizing compiler to emit position-independent `FLJX` W^X machine-code images on native targets or dynamically instantiated WasmGC modules on `wasm32`.
- **Optional LLVM IR Inspection**: `flisp compile --emit llvm` and `flisp inspect --llvm` emit placeholder-free LLVM IR for analysis without requiring LLVM to build or run Flisp.

See [docs/compiler.md](docs/compiler.md) for the full pipeline and ABI specification.

---

## Garbage Collection & Memory Architecture

Flisp's memory system is designed so GC pauses stay local, short, and completely absent from hot numeric loops:

- **Per-Isolate Private Heaps**: Each worker isolate owns an independent heap with hardware TLS allocator state (`fs:` on Linux x86-64, `TlsAlloc`/`gs:` on Windows, `tpidr_el0` on Linux AArch64). Collections stop only that single isolate — other workers keep running without cross-thread GC synchronization.
- **Sticky-Immix Generational Collector**:
  - **Bump-Pointer Nursery**: O(1) allocation for short-lived objects with minor evacuating cycles. The hosted nursery adapts to sustained survivor pressure.
  - **Immix Mature Space**: Mark-region space built from **32 KB blocks** divided into **256 × 128-byte lines** with out-of-line mark bitmaps (Blackburn & McKinley, PLDI 2008). Bump-allocates into contiguous unmarked line holes, allocates overflow blocks on demand, and performs opportunistic evacuation/compaction on fragmented blocks during major collections.
  - **Large-Object Space (LOS)**: Non-moving allocations for bulky buffers; pointer-free numeric payloads are never scanned.
  - **Precise Bitmap Tracing & Root Maps**: Compact hosted shapes, multi-word pointer bitmaps and exact compiler safepoint root maps ensure scalars are never treated as pointers and dead stack slots never retain garbage.
  - **GC-Stable Identity Hashing**: `identity-hash` preserves an opaque hash across relocations without exposing memory addresses.
  - **Ephemeron Support**: Hayes (1997) ephemeron tracing in the hosted runtime cleanly collects cyclic captured continuations.
- **Region-Checked `with-scratch` Arenas**: Stack-disciplined O(1) bump storage for pointer-free temporary buffers, statically guaranteed by the type system never to escape, box, or outlive their scope.
- **WebAssembly GC Target**: On `wasm32`, Flisp types map directly onto native WasmGC `struct` and `array` heap types with `WeakMap` identity hashing.

See [docs/gc-and-memory.md](docs/gc-and-memory.md) for full details.

---

## Build Targets

Flisp compiles to four first-class standalone targets with full language, stdlib, concurrency, reflection, and exact-arithmetic parity:

| Target (`--target`) | Output Format | SIMD & Debug | Runtime |
| --- | --- | --- | --- |
| `x86_64-linux` | Static ELF64 (NX stack) | AVX-512 / AVX2 / SSE2 kernels & `v4-*`, DWARF v4 + `.debug_frame` | Zero-libc Linux syscalls, `fs:` TLS Sticky-Immix GC, `CLONE_SETTLS` OS-thread isolates, `FLJX` W^X `eval` |
| `x86_64-windows` | ASLR PE32+ | AVX-512 / AVX2 / SSE2 kernels & `v4-*`, sorted `.pdata`/`.xdata` SEH unwind + DWARF v4 | `KERNEL32`/`BCRYPT`/`WS2_32` imports, `VirtualAlloc` + `gs:` TLS Sticky-Immix GC, `CreateThread` isolates, `FLJX` W^X `eval` |
| `aarch64-linux` | Static ELF64 (`EM_AARCH64`) | 4×-unrolled NEON kernels, `ldp`/`madd`/`fmla.2d`, DWARF v4 + `.debug_frame` | Zero-libc `svc #0` Linux syscalls, `tpidr_el0` TLS Sticky-Immix GC, `CLONE_SETTLS` isolates, `FLJX` W^X `eval` |
| `wasm32` | WebAssembly GC (`.wasm`) | `v128` SIMD, `try_table` exceptions, `return_call_ref` tail calls, Wasm DWARF | Native WasmGC structs/arrays, `node:worker_threads` + `SharedArrayBuffer` channels, dynamic WasmGC `eval`, Node.js host |

In addition, `flisp bundle` packages ahead-of-time compiled native code together with the full hosted runtime (including `--profile-alloc`, `--trace-continuations`, and `--stress-gc` support in `flisp run`).

See [docs/toolchain-and-targets.md](docs/toolchain-and-targets.md) for the complete target matrix and CLI flags.

---

## Language & Syntax Tour

### Modules, Functions, Lambda Lists & Effects

```lisp
(module demo::basics
  (export scale)

  ; Typed optional and keyword parameters with explicit effect annotation
  (defn scale ((x I64) &optional (offset I64 0) &key (factor I64 1)) I64 ! Pure
    (* (+ x offset) factor)))

; (scale 7 :factor 6) => 42
```

### Records, Sum ADTs & Exhaustive Pattern Matching

```lisp
(record Point (x I64) (y I64))

(data Shape
  (Circle I64)
  (Rect Point I64 I64))

(defn area-approx ((s Shape)) I64 ! Pure
  (match s
    ((Circle r) :when (> r 0) (* 3 (* r r)))
    ((Circle _) 0)
    ((Rect _ w h) (* w h))))
```

### Compile-Time Type Functions (`deftype`) & Protocols (`defprotocol`/`defimpl`)

```lisp
(deftype SquareMatrix (T (n I64))
  (Array T (* n n)))

(defprotocol (Describable T)
  (describe (-> (T) String)))

(defimpl (Describable Point)
  (defn describe ((p Point)) String
    (string-concat "Point(" (string-concat (i64->string (Point-x p)) ")"))))

(defn (show-item (T Describable)) ((item T)) String
  (describe item))
```

### Packed Zero-Allocation Loops & Scoped Scratch Memory

```lisp
; Lowers to an unboxed, bounds-check-free SIMD loop (AVX-512, AVX2 or SSE2 / NEON / Wasm v128)
(defn sum-u64 ((xs (ReadSlice U64))) U64
  (let ((n (length xs)))
    (loop ((i 0) (acc 0))
      (if (< i n)
          (recur (+ i 1) (+ acc (ref xs i)))
          acc))))

; Stack-disciplined O(1) non-GC scratch arena — statically prevented from escaping
(defn scratch-prefix-sum ((n USize)) U64
  (with-scratch (tmp U64 n)
    (loop ((i 0))
      (if (< i n)
          (begin (scratch-set! tmp i (+ (as-u64 i) 1u64)) (recur (+ i 1)))
          ()))
    (loop ((i 0) (acc 0u64))
      (if (< i n)
          (recur (+ i 1) (+ acc (scratch-ref tmp i)))
          acc))))
```

### Hygienic Macros & Kernel-Style Runtime Operatives (`vau`)

```lisp
; Compile-time hygienic macro (scope sets protect core `if` from local shadowing)
(defmacro when-pos (x body)
  (quasisyntax
    (if (> (unsyntax x) 0)
        (unsyntax body)
        0)))

; First-class runtime operative — eliminated completely at known call sites by peval
(def runtime-if
  (vau (test yes no) env Any
    (if (expect Bool (eval test env))
        (eval yes env)
        (eval no env))))

(defn clamp-nonneg ((x I64)) I64
  (expect I64
    (operate runtime-if (capture-environment x) (< x 0) 0 x)))
```

### Delimited Multi-Shot Continuations & Structured Concurrency

```lisp
(data OptK KNone (KSome (Continuation I64)))

; Multi-shot delimited continuation (only this Capture path uses selective CPS)
(defn cont-example () I64
  (let ((saved (cell KNone))
        (acc (cell 0)))
    (with-delimiter
      (let ((x (call/cc (fn ((k (Continuation I64)))
                          (cell-set! saved (KSome k))
                          10))))
        (cell-set! acc (+ (cell-get acc) x))
        (match (cell-get saved)
          ((KSome k)
            (cell-set! saved KNone)
            (k 20))
          (KNone (cell-get acc))))))) ; => 30

; Structured concurrency with typed channels and guaranteed child cleanup
(defn concurrent-example () I64
  (with-task-scope (s)
    (let* ((ch (the (Channel I64) (make-channel 1usize)))
           (worker (scope-spawn s (fn () I64
                     (channel-send! ch 42)
                     1))))
      (+ (channel-recv! ch) (await worker))))) ; => 43
```

---

## Quick Start

### Build the Toolchain

Requires Rust 1.98 or newer (edition 2024). No external crates or LLVM are required:

```bash
cargo build --release
```

### Common Commands

```bash
# Run a program directly in the hosted runtime
cargo run --release -- run hello.fl -I stdlib

# Build a standalone native executable for the current host
cargo run --release -- build hello.fl -I stdlib -o hello

# Cross-compile to Linux AArch64 or WebAssembly GC
cargo run --release -- build hello.fl -I stdlib --target aarch64-linux -o hello.elf
cargo run --release -- build hello.fl -I stdlib --target wasm32 -o hello.wasm
cargo run --release -- run --wasm hello.wasm

# Separate compilation (.flpkg + .fli) and private linking
cargo run --release -- compile lib.fl -I stdlib
cargo run --release -- compile app.fl -I stdlib -I .
cargo run --release -- link app.flpkg lib.flpkg -o app

# Inspect inferred effects, layouts, SSA, LLVM IR, or assembly
cargo run --release -- inspect hello.fl -I stdlib --effects --layouts --calls

# Launch the stateful incremental REPL
cargo run --release -- repl -I stdlib

# Run the paired Flisp vs. C -O3 smoke benchmark
cargo run --release -- bench --smoke

# Compare original and optimized applications against safe Rust with GC and live-set statistics
cargo run --release -- bench --applications

# Run the full compiler, runtime, stdlib, and cross-target test suite
cargo test --workspace
```

---

## Standard Library

Flisp ships 19 public standard library modules under [`stdlib/`](stdlib/) including `std::core`, `std::protocol`, `std::vec` (adaptive TimSort), `std::map` (SwissTable 8-wide SWAR hash map), `std::pvec` (persistent 32-way trie vectors), `std::pmap` (persistent CHAMP maps & sets), `std::array` (SRFI 231 zero-copy multidimensional views), `std::buffer`, `std::string` (Two-Way search), `std::math`, `std::codecs` (Base64/Hex/LEB128), `std::json` (RFC 8259), `std::io`, `std::process`, `std::time`, `std::systems`, `std::fmt`, `std::collections`, and `std::test`.

---

## Documentation

- [docs/language.md](docs/language.md) — Language specification, syntax, types, effects, macros, `vau`, and continuations
- [docs/compiler.md](docs/compiler.md) — Compiler architecture, optimization passes, and private ABI
- [docs/gc-and-memory.md](docs/gc-and-memory.md) — Sticky-Immix GC, root maps, `with-scratch`, and isolate transfer
- [docs/concurrency-and-stdlib.md](docs/concurrency-and-stdlib.md) — Structured concurrency, I/O, and standard library modules
- [docs/toolchain-and-targets.md](docs/toolchain-and-targets.md) — CLI reference, debugging/profiling, target matrix, and design references
