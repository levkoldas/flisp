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

Generic functions, protocols, and parameterized types are instantiated on demand from concrete entry points and memoized by `(definition, canonical type arguments)`, following [Rust's monomorphization collector](https://rustc-dev-guide.rust-lang.org/backend/monomorph.html). Protocol methods resolve to direct concrete calls with zero runtime dictionaries. Post-monomorphization verification re-checks sendability and `ScratchSlice` non-escape on fully substituted concrete types. Hosted `eval` reuses existing nominal instances, including instances introduced by earlier evaluations. Expanding type arguments is bounded by both nesting depth and total work, so repeated arguments cannot hide exponential growth behind a shallow type. Native images validate those same bounds before installation.

### Operative Elimination and Partial Evaluation

Following [Kraken-style compilation of f-expressions](https://arxiv.org/abs/2303.12254), `flisp-opt::peval` tracks statically known `vau` operatives, `capture-environment` scopes, `syntax->datum`/`datum->syntax` conversions, and higher-order callbacks. When an `operate` call's syntax and environment do not escape, the partial evaluator runs the normal expander and type checker on the operand syntax in the captured lexical scope and splices typed residual code directly into the caller — respecting mutation, exceptions, and continuation effects. Unresolved dynamic operatives preserve full runtime `Syntax` and `Environment` inspection.

### Selective CPS Lowering

Only functions whose effect row permits `Capture` (or that contain `call/cc` / `with-delimiter` / `with-extent`) are CPS-transformed. Pure, I/O, allocating, and raising functions remain in direct style with zero continuation-closure overhead. At effect-subtyping boundaries (`Pure <: Capture`), the compiler inserts minimal adaptation wrappers automatically while preserving optional/keyword nullable payload slots.

### SSA Optimization Pipeline

`flisp-opt::passes` operates on an explicit-CFG, block-parameter SSA IR with Euler-tour $O(1)$ dominance queries:

- **SCCP**: Wegman–Zadeck sparse conditional constant propagation with exact IEEE-754 float folding and dead block-parameter pruning. Unsigned division and remainder by a proven nonzero power of two lower to a logical shift and mask respectively. Signed arithmetic and dynamic divisors retain their checked semantics.
- **Byte classification**: Native backends can precompute a pure integer expression following a byte load. The compiler checks every possible input, shares equal tables within a function and retains the original checked load. Wider results, observable intermediate values and potentially trapping arithmetic keep the scalar path.
- **GVN & LICM**: Iterative global value numbering with `LoadField` CSE (invalidated cleanly at synchronization/write barriers) and RPO fixpoint loop-invariant code motion.
- **SROA**: Private cells and mutable record fields can stay in SSA across branches and loops. Unobserved record fields and private rest-argument packs need no heap storage. A locally consumed record or sum can flow through joins as only the fields that are read, plus a tag when needed. Direct constructor producers, including eligible tail recursion, can be specialized into a matching caller. Observable escapes keep the original reference or materialize it once on the escaping path; opaque calls retain the boxed ABI. Inactive payloads are not dereferenced speculatively. A value created before a continuation capture keeps its identity across repeated resumes. Repeated matches on an existing immutable sum can reuse its tag and payload loads.
- **Slice views**: Whole-buffer projections can use the owner directly for indexing, length, reduction and byte reads. Hosted native code can consume a single-use window without allocating a slice descriptor, including for overlapping copies and fills. Bounds are checked against the immediate parent before any writes. Views whose identity escapes retain their descriptor.
- **Call specialization**: Direct calls replace known function references. A private closure used only as a callee can pass captures as arguments instead of allocating an environment. Inlining preserves call-site provenance for DWARF.
- **Dead arguments**: Demand propagates through recursive calls, block parameters, and pure computations. A join carries equal values only once when all incoming edges agree, including loop backedges. Private signatures and callers shrink together. Exported, imported, and address-taken signatures stay intact within a build; discarded arguments still execute observable effects and potentially diverging calls.
- **Bounds-Check Elimination (BCE)**: Range analysis removes redundant slice/buffer/array bounds checks across counted loops, countdown loops, offset loops, and constant indices, then refines interprocedural effect summaries to strip proven-dead `Raise` effects.
- **Loop planning**: Counted loops can run two or four iterations per branch, with independent accumulators for associative integer reductions. The optimizer keeps the remainder in scalar order and never reassociates ordinary floating-point addition. A separate vector plan describes source streams, interleaved fields, lane operations and the final store or reduction. Native x86-64 and AArch64 also vectorize proven string-to-buffer copies and conditional byte shifts, including ASCII case conversion over subranges.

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
4. Idiom recognition lowers the loop to four independent AVX-512 or AVX2 `vpaddq` chains or baseline SSE2 (`movdqu` + `paddq`) on x86-64, 4×-unrolled NEON (`ld1` + `add.2d` + `addp`) on AArch64, and `i64x2` `v128` SIMD on WebAssembly GC.

On x86-64, recognized packed affine reductions ($\sum (a x + b) \bmod 2^{64}$) factor out the multiply/bias after an unboxed vector sum, and packed affine transforms emit length and overlap/direction guards so disjoint, identical, and safe-direction windows run vectorized while unsafe overlaps fall back to the exact scalar order.

Native code also recognizes contiguous copies between packed buffers and byte ranges copied from strings. Forward and backward loops can use different source and destination offsets. The SSE2 and NEON paths check both windows before writing, then save the final packet before any overlapping stores. Short ranges, overflowing offsets, failed bounds and overlaps where later reads depend on earlier stores use the original loop, preserving partial writes and exceptions. Copies of references retain their GC barriers.

`reduce-ordered` and `reduce-fast` sum a packed buffer, frozen buffer or slice of fixed-width integers or floats. An optional seed is used exactly once; an empty range returns it unchanged (zero if omitted). Integers wrap at the element width. Floating-point `reduce-ordered` adds each element in source order, while `reduce-fast` allows reassociation and may round differently across targets. Native x86-64 and AArch64 can sum directly over a checked subrange without allocating a slice. `vec-i64-sum` uses just the initialized prefix.

General vector plans describe one or two homogeneous slice streams. Eligible lanes include signed and unsigned 8-, 16-, 32- and 64-bit integers, and strict F32/F64 maps. The compiler can combine wrapping arithmetic, bit operations, constant shifts, integer comparisons and selects. It can reduce using modular addition or multiplication, AND, OR or XOR and apply a constant or parameter seed exactly once. Ordered floating-point reductions remain ordered; a multiply followed by an add is not fused. Forward and backward stores respect the original alias order. Length and overlap checks branch to the original code when the fast path cannot preserve behavior.

For 64-bit integers a loop guarded by `i + 1 < length` and advancing by two can multiply adjacent words and sum the products without consuming an incomplete pair. Groups of four work similarly. Single-stream reductions can also be recognized inside larger functions: a region fast path must preserve the incoming accumulator, all other live values and the original exit. Calls, possible traps and unproved dependences are not speculated. The backend can decline a plan, for example when register pressure would cause spills.

x86-64 uses AVX2 packets, optionally AVX-512VL/DQ qword products, and masked 512-bit word and byte sums on supported processors. Long 32- and 64-bit maps peel elements at the starting end of the traversal to align stores. AArch64 uses NEON for whole-function plans. WasmGC selects packet operations or unrolled scalar work according to lane and array-access costs. Byte counting periodically widens accumulators before overflow. Search returns the first match without reading outside the slice.

### Register Allocation and Backend Codegen

- **Register Allocation**: Linear scan tracks live segments across CFG branches, weights spills by loop depth and use density, and coalesces loop edges and incoming and return registers. A split slice pointer and length have independent lifetimes. Disjoint intervals reuse spill slots and, separately, traced root slots. Backward CFG liveness selects the exact root mask at each safepoint. Leaf functions can omit their frame.
- **Hosted string construction**: Single-use integer, floating-point, Boolean and character formatting and concatenations can feed one allocation for up to eight parts, even across scalar casts and simple arithmetic. Other uses, calls and potentially throwing operations keep the temporary. Profiling charges the result to the outer concatenation. Text inputs stay rooted across allocation; scalar parts are not roots. A terminal `bytes->string` can reuse a fresh private byte buffer after UTF-8 validation. This includes a private copy made with `string->bytes`. For up to 32 bytes the hosted native backends check for ASCII inline, falling back to full UTF-8 handling when needed. Aliases, captured continuations and malformed input retain copying semantics. The allocation remains charged to the buffer site.
- **Hosted string windows**: Single-use slices and trims can feed parsing, comparisons, searches, lengths, indexing, symbol interning, byte conversion and concatenation without constructing intermediate strings. Byte ranges still check both UTF-8 boundaries in evaluation order. An index into a window is relative to that window. Escaping substrings remain distinct objects.
- **Hosted decimal parsing**: The native backends fold valid integer and finite floating-point literals. For dynamic strings and slices, the native fast paths handle an optional sign and up to nineteen ASCII digits on x86-64 or eight on AArch64. On x86-64, `string->f64` can also handle a decimal point before or within the significand and a signed exponent of up to three digits. For larger powers it uses a compact product table that covers normal and subnormal results, falling back to the runtime if the error interval reaches a rounding midpoint. The x86-64 path skips surrounding ASCII whitespace on inputs up to 64 bytes. Other inputs, including Unicode whitespace and invalid ranges, use the runtime parser.
- **Hosted packed equality**: Comparisons of scalar buffers, arrays, slices and frozen buffers use their known element layouts. Single-use views and subranges can be compared directly without allocating slice objects. Floating-point comparisons treat signed zeros as equal and NaNs as unequal, including when the operands alias.
- **Native buffer loops**: x86-64 and AArch64 can fill consecutive buffer elements with a repeated scalar or clear references in bulk. Checked loops fall back to individual stores when a range might wrap or exceed the buffer, so writes before a bounds error are preserved. Non-null reference writes still use the collector's write barrier.
- **Byte classification**: Native string-to-buffer loops can copy, shift a byte range or replace a matching byte using SSE2 or NEON. Native loops can replace a self-contained byte transformation with a read-only lookup table, including packed two-byte results such as hexadecimal digits. Intermediates used elsewhere and shifts that could trap stay explicit.
- **Hosted packed allocation**: On x86-64 and AArch64, zeroed and filled buffers and arrays with up to 256 bytes of payload can be constructed directly in the nursery. Larger requests, nursery exhaustion, large-object placement, stress collection and site profiling go through the runtime.
- **String literals**: Native backends fold literal lengths and predicates, and compare short literal keys, prefixes and suffixes directly after checking the input length. For one- and two-byte literal searches, x86-64 and AArch64 test up to 16 candidate positions at once, or 64 with AVX2, and return the first matching byte offset. Hosted search, slicing, trimming, byte conversion and concatenation can borrow single-use text from the program constant pool without allocating a managed copy. Literal values that escape or participate in identity comparisons keep their object identity.
- **String indexing**: When the only uses of `string->bytes` are length and indexed reads, the optimized code reads the original UTF-8 bytes directly. Mutation, escape or identity checks keep an independent copy. Whole-string byte sums, counts and first-match scans can use the same SIMD kernels as byte slices on x86-64, AArch64 and WebAssembly GC without copying the string. Bounded byte-search loops can return the absolute index of a match or the supplied upper bound. If that bound exceeds the string length, the original loop runs so an early match can still precede a bounds error. Dominating byte-length guards on the same string can remove repeated bounds checks. A derived pointer is reused across loop iterations only when the loop cannot collect.
- **x86-64**: Unsigned constant division and remainder use shifts or a precomputed reciprocal. Memory-operand folding, compare+branch fusion, `lea` and 2-op peepholes, Win64 stack probes (`>= 4096`), and sorted `.pdata`/`.xdata` SEH unwind tables.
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
| Hosted bundle | executable | `FlispBundle\0\r\n\x1a\n` | Self-contained host executable appending a serialized `FLNP` version 11 native program image + SHA-256 footer onto the `flisp` runtime binary. |

### Object Layouts

- The Flisp word is 64 bits across all targets (`ISize`/`USize` are 64-bit).
- Hosted records start their fields at byte 8. Hosted sums store an explicit tag at byte 8 and fields from byte 16. The header describes the precise pointer mask directly or indexes an isolate-local wide shape. Null is not a public constructor.
- Closures and standalone native aggregates keep their length and trailing bitmap (one word per 64 fields). Only active pointer slots are traced.
- `Any` carries an exact type tag/descriptor ID alongside a full 64-bit scalar or traced GC reference payload.

### Separate Compilation and Private Linking

`flisp compile lib.fl --target T` produces `lib.flpkg` and `lib.fli`; `flisp link app.flpkg lib.flpkg --target T -o app` links them without reading source or `.fli` files:

- Package order on the command line does not change the output image.
- Unreachable packages are pruned before layout; WasmGC performs link-time section GC across functions, globals, and rec-group types.
- Nominal layout contracts are verified transitively across packages; mismatched contracts, corrupted checksums, or cross-target mixes are rejected.
- Reachable module initializers run once in topological dependency order, with idempotent init guards for shared runtime subsystems.
- Cross-package proper tail calls support argument-area resizing on x86-64 and AArch64 without leaking caller frames.
