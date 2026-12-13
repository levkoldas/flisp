# Toolchain, Build Targets, and References

## CLI Reference (`flisp`)

All compiler, runtime, packaging, inspection, and benchmarking tools live under the single `flisp` driver:

| Command | Purpose |
| --- | --- |
| `flisp build <file.fl> [--target T] [-I dir] [-o out] [-O0\|-O2] [-g]` | Compile a standalone native executable (ELF64 / PE32+) or WebAssembly GC module (`.wasm`). Defaults to host target. |
| `flisp bundle <file.fl> [-I dir] [-o exe] [-O0\|-O2]` | Compile ahead of time and embed the program with the full hosted native runtime (`x86_64-linux`, `x86_64-windows`, `aarch64-linux`). |
| `flisp compile <file.fl> [--emit pkg\|llvm\|asm] [--target T] [-I dir] [-o out] [-O0\|-O2] [-g]` | Emit a `.flpkg` object + sibling `.fli` compiler interface (`--emit pkg`, default), placeholder-free LLVM IR (`--emit llvm`), or assembly listing (`--emit asm`). |
| `flisp link <pkg1.flpkg> ... [--target T] [--entry main] [-o out]` | Link separately compiled `.flpkg` objects into an ELF64, PE32+, or WasmGC binary without reading sources or `.fli` files. |
| `flisp run <file.fl> [-I dir] [-O0\|-O2] [--stress-gc] [--profile-alloc] [--trace-continuations]` | Compile and run in the hosted native runtime with optional GC stress testing, allocation profiling, or continuation frame tracing. |
| `flisp run --wasm <image.wasm> [arg ...]` | Execute a compiled WasmGC module via the Node.js reference host. |
| `flisp repl [-I dir] [-O0\|-O2]` | Stateful incremental REPL preserving live `Cell`/binding state without re-running prior `def` side effects. Supports `:type`, `:expand`, `:ir`, `:load`, `:import`, `:gc`, `:reset`, `:help`, `:quit`. |
| `flisp test [file.fl\|dir] [--target T] [-I dir] [-O0\|-O2]` | Run test cases in isolated hosted processes, or compile and run standalone artifacts (`--target T`) comparing `.stdout`, `.stderr`, `.exit`, and `.compile-error` expectations. |
| `flisp inspect <file.fl\|pkg.flpkg\|iface.fli\|exe> [flags]` | Inspect inferred layouts (`--layouts`), effects (`--effects`), specialized/tail call sites (`--calls`), SSA (`--ssa`), LLVM IR (`--llvm`), assembly (`--asm`), root maps (`--roots`), `.fli` exports, `.flpkg` relocations, or binary ELF/PE/Wasm sections without source. |
| `flisp bench [--target host\|wasm32] [--smoke]` | Run paired interleaved benchmarks against `C -O3` (host `gcc` or Wasm `clang` + Node.js) plus compiler, private-object, and GC workloads. |
| `flisp dist <new-dir> --stdlib <dir>` | Install a relocatable side-by-side `flisp` binary and `stdlib/` directory (discovered automatically without `-I` or `FLISP_PATH`). |

Artifacts are written to sibling temporary files and renamed into place atomically upon success. Unknown flags, repeated single-value options, and missing option arguments are rejected before reading inputs; use `--` before filenames starting with `-`.

---

## Debugging, Profiling, and Inspection

- **Debug Info (`-g`)**: Emits DWARF v4 `.debug_line`, `.debug_info` (including `DW_TAG_base_type`, inline call trees preserved across `.flpkg` linkage, `DW_AT_frame_base`, typed parameters/locals with `.debug_loc` live-range location lists), `.debug_abbrev`, `.debug_ranges`, `.debug_loc`, and `.debug_frame` CFI unwind records on ELF64 and PE32+, plus Wasm DWARF custom sections on WebAssembly.
- **Win64 SEH Unwind Tables**: Every PE32+ executable unconditionally includes sorted `.pdata`/`.xdata` `RUNTIME_FUNCTION` + `UNWIND_INFO` entries covering user functions, embedded runtime helpers, and scalar/linked packages.
- **Allocation Profiling (`--profile-alloc`)**: Reports managed allocation counts and bytes grouped by type and source origin.
- **Continuation Tracing (`--trace-continuations`)**: Logs captured source frames at `call/cc` capture and each resumption.

---

## Target Matrix

All four reference targets are compiled directly by the Rust toolchain into standalone executables with full language, stdlib, concurrency, reflection, and exact-arithmetic parity:

| Target (`--target`) | Output Format | SIMD & Codegen | Embedded Runtime & OS Integration |
| --- | --- | --- | --- |
| `x86_64-linux` | Static ELF64 (`PT_GNU_STACK` NX) | Baseline SSE2 kernels (`movdqu+paddq`, `pcmpeqb+psadbw`, `pmovmskb+bsf`, affine transforms, inline `v4-*`), loop rotation, DWARF v4 + `.debug_frame` | Zero-libc Linux syscalls (`SIGPIPE` ignore, `EINTR` retries, `/etc/resolv.conf` UDP DNS, TCP, processes), `fs:` TLS Sticky-Immix GC, `CLONE_SETTLS` OS-thread isolates, `FLJX` W^X `mmap`/`mprotect` runtime `eval`. |
| `x86_64-windows` | ASLR PE32+ (`DIR64` relocs) | Baseline SSE2 kernels + inline `v4-*`, Win64 stack probes, sorted `.pdata`/`.xdata` SEH unwind tables, DWARF v4 | `KERNEL32.dll` + `BCRYPT.dll` + `WS2_32.dll` (`getaddrinfo`), demand-committed `VirtualAlloc` arenas, `TlsAlloc`/`gs:` TLS Sticky-Immix GC, Win32 `CreateThread` + `SRWLOCK`/`CONDITION_VARIABLE` isolates, `FLJX` W^X `VirtualAlloc`/`VirtualProtect` runtime `eval`. |
| `aarch64-linux` | Static ELF64 (`EM_AARCH64`) | 4×-unrolled NEON kernels (`ld1+add.2d+addp`, `cmeq.16b+addv`/`umaxv+rbit+clz`), `ldp`/`madd`/fused `cmp`+`b.cc`, NEON `2D` `v4-*` + `fmla.2d`, DWARF v4 + `.debug_frame` | Zero-libc `svc #0` Linux syscalls, `tpidr_el0` TLS Sticky-Immix GC, `CLONE_SETTLS` OS-thread isolates, `FLJX` W^X runtime `eval` with `dc cvau`/`ic ivau`/`isb` I-cache synchronization. |
| `wasm32` | WebAssembly GC (`.wasm`) | `v128` SIMD (`i64x2`, `v128.bitselect`, `extadd_pairwise`, `i8x16.eq`/`bitmask`, `v4-*`), `try_table` exceptions, `return_call_ref` tail calls, Wasm DWARF custom sections | Native WasmGC structs/arrays, `WeakMap` `IdentityHash`, `node:worker_threads` isolates sharing compiled `WebAssembly.Module` + `SharedArrayBuffer` channel hub, dynamic WasmGC `eval` compilation, Node.js reference host (`flisp.platform`). |

### Host Requirements

- **Building `flisp`**: Rust (edition 2024). Zero external crate dependencies.
- **Running `wasm32` targets**: Node.js 22+ (with WebAssembly GC, typed function references, exception handling, and `v128` SIMD).
- **Running `flisp bench`**: `gcc` (or `CC`) for native C comparisons; `clang` with `wasm32` support + Node.js for `flisp bench --target wasm32`.

---

## Design References

- **Operatives, Environments & Continuations**: [Opus](https://github.com/yaoshiu/opus) · [The Kernel Programming Language](https://web.cs.wpi.edu/~jshutt/kernel.html) ([Kernel Report](https://ftp.cs.wpi.edu/pub/techreports/pdf/05-07.pdf)) · [Practical Compilation of f-Expressions (Kraken)](https://arxiv.org/abs/2303.12254)
- **Macros & Pattern Matching**: [Racket Identifier Comparison](https://docs.racket-lang.org/reference/stxcmp.html) · [Maranget's Warnings for Pattern Matching](https://moscova.inria.fr/~maranget/papers/warn/warn.html)
- **Types, Protocols & Lambda Lists**: [Qualified Types (Jones)](https://web.cecs.pdx.edu/~mpj/pubs/rev-qual-types.pdf) · [Rust Coherence](https://rustc-dev-guide.rust-lang.org/coherence.html) · [Clojure Protocols](https://clojure.org/reference/protocols) · [Common Lisp Lambda Lists](https://www.lispworks.com/documentation/HyperSpec/Body/03_da.htm)
- **Tail Calls & Structured Concurrency**: [R7RS Proper Tail Recursion](https://standards.scheme.org/corrected-r7rs/r7rs-Z-H-5.html) · [JEP 428: Structured Concurrency](https://openjdk.org/jeps/428)
- **Garbage Collection**: [Immix: A Mark-Region Garbage Collector (Blackburn & McKinley, PLDI 2008)](https://www.steveblackburn.org/pubs/papers/immix-pldi-2008.pdf) · [MMTk Collector Designs](https://www.mmtk.io/status)
- **Private Calling Conventions**: [Go internal ABI](https://go.dev/src/cmd/compile/abi-internal) · [LLVM calling conventions](https://llvm.org/docs/LangRef.html#calling-conventions) · [Arm AAPCS64](https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst) · [Clang preserve_none](https://clang.llvm.org/docs/AttributeReference.html#preserve-none)
- **Call and Frame Optimization**: [Selective Lambda Lifting](https://arxiv.org/abs/1910.11717) · [LLVM dead argument elimination](https://www.llvm.org/docs/doxygen/DeadArgumentElimination_8cpp_source.html) · [Binaryen dead argument elimination](https://github.com/WebAssembly/binaryen/blob/main/src/passes/DeadArgumentElimination.cpp) · [LLVM x86 LEA selection](https://www.llvm.org/docs/doxygen/X86FixupLEAs_8cpp_source.html) · [LLVM stack slot coloring](https://llvm.org/docs/doxygen/StackSlotColoring_8cpp_source.html) · [LLVM statepoints](https://llvm.org/docs/Statepoints.html)
- **Wasm Call Lowering**: [V8 typed-call optimization](https://v8.dev/blog/wasm-speculative-optimizations) · [Wasm validation](https://webassembly.github.io/spec/core/appendix/algorithm.html) · [V8 signature limits](https://github.com/v8/v8/blob/main/src/wasm/wasm-limits.h)
- **Text Algorithms**: [Rust Two-Way search](https://github.com/rust-lang/rust/blob/main/library/core/src/str/pattern.rs) · [Go replacement sizing](https://go.dev/src/strings/strings.go#L1136) · [Rust radix formatting](https://github.com/rust-lang/rust/blob/main/library/core/src/fmt/num.rs)
- **Compiler, Codegen & Data Structures**: [Rust Monomorphization](https://rustc-dev-guide.rust-lang.org/backend/monomorph.html) · [Beyond Relooper (Ramsey, ICFP 2022)](https://doi.org/10.1145/3547621) · [WebAssembly GC Specification](https://webassembly.github.io/gc/core/binary/types.html) · [SRFI 231: Intervals and Generalized Arrays](https://srfi.schemers.org/srfi-231/srfi-231.html) · [CHAMP (Steindorfer & Vinju, OOPSLA 2015)](https://michael.steindorfer.name/publications/oopsla15.pdf)
