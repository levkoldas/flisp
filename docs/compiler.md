# Compiler Architecture, Optimization, and Private ABI

Flisp is implemented as a self-contained, zero-third-party-dependency Rust workspace of 10 crates. It compiles source directly to native machine code (`x86_64-linux`, `x86_64-windows`, `aarch64-linux`) and WebAssembly GC (`wasm32`) with embedded zero-libc runtimes — LLVM is not a build or runtime dependency (LLVM IR is emitted optionally via `compile --emit llvm` or `inspect --llvm`).

## Workspace Crates

| Crate | Role |
| --- | --- |
| `flisp-common` | Spans, source map, diagnostics, symbol interner, SHA-256 fingerprints, effect sets/rows, exact `BigInt`, target triples, atomic artifact staging. |
| `flisp-syntax` | UTF-8 S-expression reader, `Datum`, `Syntax`, scope sets. |
| `flisp-ir` | Core AST, typed AST, type/protocol/layout definitions, SSA CFG IR, `.flpkg` package format, `.fli` compiler interface wire format. |
| `flisp-expand` | Module loader, hygienic scope-set expander (`BindingStore`), deterministic sandboxed macro evaluator, `.fli` interface importer. |
| `flisp-types` | Bidirectional type inference, Simple-sub directional effect subtyping & solver, `deftype` evaluator, protocol coherence/bounds, Maranget `match` usefulness & exhaustiveness. |
| `flisp-opt` | Demand-driven monomorphization, Kraken-style partial evaluation & operative elimination, selective CPS lowering, SSA lowering, SSA optimization pipeline. |
| `flisp-gc` | Hosted Sticky-Immix generational GC (copying nursery, 32 KB Immix blocks/128 B lines, large-object space, `ScratchArena`, ephemeron tracing, telemetry). |
| `flisp-runtime` | Hosted native execution engine, `NativeProgram` JIT image & serialization for `flisp bundle`, runtime `eval`, profiling, continuation tracing. |
| `flisp-codegen` | Register allocator, x86-64 / AArch64 / WasmGC emitters, ELF64 & PE32+ & Wasm object writers/linkers, DWARF v4 + Win64 `.pdata`/`.xdata`, `FLJX` eval images, embedded target runtimes, LLVM IR emitter. |
| `flisp-cli` | Unified `flisp` driver (`build`, `bundle`, `compile`, `link`, `run`, `test`, `inspect`, `repl`, `bench`, `dist`), standalone reflection/concurrency/stdlib runtime injection, Node.js Wasm platform host. |

---

## Compilation Pipeline

```
Source (.fl) / Interfaces (.fli)
        │
        ▼
  1. Read & Hygienic Expand (flisp-syntax, flisp-expand)
        │  Scope sets, macro sandbox, unique BindingIds
        ▼
  2. Type & Effect Elaboration (flisp-types)
        │  Bidirectional inference, Simple-sub effect rows,
        │  deftype reduction, protocol bounds, Maranget match checking
        ▼
  3. Demand-Driven Monomorphization (flisp-opt::monomorph)
        │  Concrete specializations, direct protocol dispatch,
        │  post-monomorphization sendability & scratch-escape checks
        ▼
  4. Selective CPS Lowering (flisp-opt::cps)
        │  Direct style for non-Capture code; resumable CPS only
        │  where Capture/Continuation requires it (incl. match guards & scopes)
        ▼
  5. Partial Evaluation & Operative Elimination (flisp-opt::peval)
        │  Alpha-safe specialization of known vau/operate/eval sites
        │  and higher-order callbacks
        ▼
  6. SSA Lowering & Optimization (flisp-opt::lower, passes, inline)
        │  SCCP, GVN, LICM, SROA, BCE, loop unrolling, SIMD idiom
        │  recognition, interprocedural effect refinement, DCE
        ▼
  7. Target Codegen & Private Linking (flisp-codegen)
        │  x86-64 ELF64 / PE32+, AArch64 ELF64, WasmGC, or LLVM IR
```

Pass `-O0` to skip optional partial evaluation and SSA optimization passes (mandatory type specialization, CPS lowering, and native lowering still run), or `-O2` (default) for the full pipeline.

---

## Key Optimization Passes

### Demand-Driven Monomorphization

Generic functions, protocols, and parameterized types are instantiated on demand from concrete entry points and memoized by `(definition, canonical type arguments)`, following [Rust's monomorphization collector](https://rustc-dev-guide.rust-lang.org/backend/monomorph.html). Protocol methods resolve to direct concrete calls with zero runtime dictionaries. Post-monomorphization verification re-checks sendability and `ScratchSlice` non-escape on fully substituted concrete types.

### Operative Elimination and Partial Evaluation

Following [Kraken-style compilation of f-expressions](https://arxiv.org/abs/2303.12254), `flisp-opt::peval` tracks statically known `vau` operatives, `capture-environment` scopes, `syntax->datum`/`datum->syntax` conversions, and higher-order callbacks. When an `operate` call's syntax and environment do not escape, the partial evaluator runs the normal expander and type checker on the operand syntax in the captured lexical scope and splices typed residual code directly into the caller — respecting mutation, exceptions, and continuation effects. Unresolved dynamic operatives preserve full runtime `Syntax` and `Environment` inspection.

### Selective CPS Lowering

Only functions whose effect row permits `Capture` (or that contain `call/cc` / `with-delimiter` / `with-extent`) are CPS-transformed. Pure, I/O, allocating, and raising functions remain in direct style with zero continuation-closure overhead. At effect-subtyping boundaries (`Pure <: Capture`), the compiler inserts minimal adaptation wrappers automatically while preserving optional/keyword nullable payload slots.

### SSA Optimization Pipeline

`flisp-opt::passes` operates on an explicit-CFG, block-parameter SSA IR with Euler-tour $O(1)$ dominance queries:

- **SCCP**: Wegman–Zadeck sparse conditional constant propagation with exact IEEE-754 float folding and dead block-parameter pruning.
- **GVN & LICM**: Iterative global value numbering with `LoadField` CSE (invalidated cleanly at synchronization/write barriers) and RPO fixpoint loop-invariant code motion.
- **SROA**: Scalar replacement of non-escaping record allocations and rest-argument packs.
- **Call specialization**: Direct calls replace known function references. A private closure used only as a callee can pass captures as arguments instead of allocating an environment. Inlining preserves call-site provenance for DWARF.
- **Dead arguments**: Demand propagates through recursive calls, block parameters, and pure computations. Private signatures and callers shrink together. Exported, imported, and address-taken signatures stay intact within a build; discarded arguments still execute observable effects and potentially diverging calls.
- **Bounds-Check Elimination (BCE)**: Range analysis removes redundant slice/buffer/array bounds checks across counted loops, countdown loops, offset loops, and constant indices, then refines interprocedural effect summaries to strip proven-dead `Raise` effects.
- **Loop Unrolling & Vector-Idiom Recognition**: 2× counted-loop unrolling plus recognition of `U64SumReduction`, `ByteSumReduction`, `ByteCountScan`, `ByteFindScan`, and alias-guarded `U64AffineTransform`.

### Reference Kernel Lowering

```lisp
(defn sum-u64 ((xs (ReadSlice U64))) U64
  (let ((n (length xs)))
    (loop ((i 0) (acc 0))
      (if (< i n)
          (recur (+ i 1) (+ acc (ref xs i)))
          acc))))
```

1. `loop`/`recur` lowers to an SSA loop header with unboxed `i: USize` and `acc: U64` block parameters.
2. BCE proves `i < n` dominates `(ref xs i)`, removing the bounds check and refining the function's effect to allocation-free, non-raising `Read`.
3. The backing pointer is hoisted outside the loop (`SliceDataPtr`).
4. Idiom recognition lowers the loop directly to baseline SSE2 (`movdqu` + `paddq`) on x86-64, 4×-unrolled NEON (`ld1` + `add.2d` + `addp`) on AArch64, and `i64x2` `v128` SIMD on WebAssembly GC.

On x86-64, recognized packed affine reductions ($\sum (a x + b) \bmod 2^{64}$) factor out the multiply/bias after an unboxed vector sum, and packed affine transforms emit length and overlap/direction guards so disjoint, identical, and safe-direction windows run vectorized while unsafe overlaps fall back to the exact scalar order.

### Register Allocation and Backend Codegen

- **Register Allocation**: Loop-aware linear scan favors incoming and return registers. Disjoint intervals reuse spill slots and, separately, traced root slots. Backward CFG liveness selects the exact root mask at each safepoint. Leaf functions can omit their frame.
- **x86-64**: Memory-operand folding, compare+branch fusion, `lea` and 2-op peepholes, Win64 stack probes (`>= 4096`), and sorted `.pdata`/`.xdata` SEH unwind tables.
- **AArch64**: `ldp`, `madd`, fused `cmp`/`b.cc`, inline NEON `popcnt` and `2D` `v4-*` (with `fmla.2d`), and exact GC shadow-stack root-map patching.
- **WasmGC**: Structured Ramsey ("Beyond Relooper") CFG reconstruction, canonical Tarjan rec-group type interning keyed by nominal `abi_identity`, nullable ref parameters (`0x63`) for omitted `&optional`/`&key` ref payloads, `br_table` dense switches, `try_table` exceptions, `return_call` / `return_call_ref` proper tail calls, and `v128` SIMD.

---

## Private ABI and Binary Formats

Flisp’s ABI is deliberately custom, private, and nonstandard. **Source semantics are the contract.** The compiler may specialize argument and result passing, register use, stack frames, and data layouts for the target and workload. Choose conventions for the quality of the generated machine code, not for conformance to a C or platform ABI. Reusing a platform convention where it works well does not make it a compatibility guarantee.

Callers, callees, the runtime, and the linker must agree on each convention, including GC roots, unwinding, and proper tail calls. These conventions may change between compiler builds; rebuild affected packages from source rather than preserving an old binary interface.

### Language Calls

| Target | Argument words, in order | Result |
| --- | --- | --- |
| x86-64 Linux | `rdi rsi rdx rcx r8 r9 r10 r11` | `rax` |
| x86-64 Windows | `rcx rdx r8 r9 r10 r11` | `rax` |
| AArch64 Linux | `x0–x7 x12–x15` | `x0` |

Native calls pass overflow words in a 16-byte-aligned area released by the callee. A tail transfer reuses or resizes that area instead of growing the call stack. Windows language calls do not reserve Win64 home space. A closure takes its environment first; a named function used as a value has an adapter that removes that word. Numeric kernels can split a slice into data and length, including across the register/stack boundary. Managed calls retain a traced descriptor.

On x86-64, linked runtime calls use a five-byte relative call. Hosted calls use a six-byte RIP-relative indirect call through an image-local table with one pointer per used helper. The table is bound before the image becomes executable. LLVM inspection uses `fastcc` even for `main`; it describes internal calls, not the physical register assignment or a C entry point.

WasmGC specializes known callable values, forwards nonescaping captures as typed parameters, and uses typed function references for dynamic dispatch. The linker shares equivalent callable adapters. Escaping and recursively patched closures keep their object identity.

### Foreign Calls

Flisp does not expose a public foreign ABI or target a general-purpose C FFI. Keep foreign calls private to the compiler and runtime. At a required boundary, such as a Linux syscall, a Win32 API call, or a Wasm host import, the backend must honor the external contract. Adapt arguments and results there rather than imposing that contract on Flisp functions or exposing managed object layouts to libraries.

### Binary Formats

These artifacts are private. The package representation fingerprint identifies the calling convention. Hosted images and eval images reject incompatible revisions; rebuild with the same compiler that runs the program.

| Artifact | Extension | Magic | Contents |
| --- | --- | --- | --- |
| Package object | `.flpkg` | `FLPK` | Target machine code or Wasm object fragment, symbolic relocations, type descriptors, root maps, DWARF/unwind metadata, SHA-256 checksum. |
| Compiler interface | `.fli` | `FLIF` | Canonical target-checked signatures, nominal layout contracts, `deftype` functions, `defprotocol`/`defimpl` exports, SHA-256 checksum. |
| Eval code image | `.fljx` | `FLJ2` | Relocatable position-independent native code + rodata + runtime stub table emitted by `flisp __compile-eval` and mapped W^X RX at runtime. |
| Hosted bundle | executable | `FlispBundle\0\r\n\x1a\n` | Self-contained host executable appending a serialized `FLNP` version 2 native program image + SHA-256 footer onto the `flisp` runtime binary. |

### Object Layouts

- The Flisp word is 64 bits across all targets (`ISize`/`USize` are 64-bit).
- Records and sums pack typed fields with exact alignment; option-over-reference sums use a zero-overhead null niche where applicable.
- Every native nominal type and closure carries a descriptor with a precise multi-word pointer bitmap (one word per 64 fields) so the GC scans only active reference slots and never mistakes scalars for pointers.
- `Any` carries an exact type tag/descriptor ID alongside a full 64-bit scalar or traced GC reference payload.

### Separate Compilation and Private Linking

`flisp compile lib.fl --target T` produces `lib.flpkg` and `lib.fli`; `flisp link app.flpkg lib.flpkg --target T -o app` links them without reading source or `.fli` files:

- Package order on the command line does not change the output image.
- Unreachable packages are pruned before layout; WasmGC performs link-time section GC across functions, globals, and rec-group types.
- Nominal layout contracts are verified transitively across packages; mismatched contracts, corrupted checksums, or cross-target mixes are rejected.
- Reachable module initializers run once in topological dependency order, with idempotent init guards for shared runtime subsystems.
- Cross-package proper tail calls support argument-area resizing on x86-64 and AArch64 without leaking caller frames.
