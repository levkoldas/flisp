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
| `flisp bench --applications [--smoke]` | Measure native allocation-heavy applications against safe Rust with checksum verification and GC statistics. |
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
| `x86_64-linux` | Static ELF64 (`PT_GNU_STACK` NX) | AVX-512 and AVX2 dispatch, baseline SSE2 kernels (`movdqu+paddq`, `pcmpeqb+psadbw`, `pmovmskb+bsf`, affine transforms, inline `v4-*`), loop rotation, DWARF v4 + `.debug_frame` | Zero-libc Linux syscalls (`SIGPIPE` ignore, `EINTR` retries, `/etc/resolv.conf` UDP DNS, TCP, processes), `fs:` TLS Sticky-Immix GC, `CLONE_SETTLS` OS-thread isolates, `FLJX` W^X `mmap`/`mprotect` runtime `eval`. |
| `x86_64-windows` | ASLR PE32+ (`DIR64` relocs) | AVX-512 and AVX2 dispatch, baseline SSE2 kernels + inline `v4-*`, Win64 stack probes, sorted `.pdata`/`.xdata` SEH unwind tables, DWARF v4 | `KERNEL32.dll` + `BCRYPT.dll` + `WS2_32.dll` (`getaddrinfo`), demand-committed `VirtualAlloc` arenas, `TlsAlloc`/`gs:` TLS Sticky-Immix GC, Win32 `CreateThread` + `SRWLOCK`/`CONDITION_VARIABLE` isolates, `FLJX` W^X `VirtualAlloc`/`VirtualProtect` runtime `eval`. |
| `aarch64-linux` | Static ELF64 (`EM_AARCH64`) | 4×-unrolled NEON kernels (`ld1+add.2d+addp`, `cmeq.16b+addv`/`umaxv+rbit+clz`), `ldp`/`madd`/fused `cmp`+`b.cc`, NEON `2D` `v4-*` + `fmla.2d`, DWARF v4 + `.debug_frame` | Zero-libc `svc #0` Linux syscalls, `tpidr_el0` TLS Sticky-Immix GC, `CLONE_SETTLS` OS-thread isolates, `FLJX` W^X runtime `eval` with `dc cvau`/`ic ivau`/`isb` I-cache synchronization. |
| `wasm32` | WebAssembly GC (`.wasm`) | `v128` SIMD (`i64x2`, `v128.bitselect`, `extadd_pairwise`, `i8x16.eq`/`bitmask`, `v4-*`), `try_table` exceptions, `return_call_ref` tail calls, Wasm DWARF custom sections | Native WasmGC structs/arrays, `WeakMap` `IdentityHash`, `node:worker_threads` isolates sharing compiled `WebAssembly.Module` + `SharedArrayBuffer` channel hub, dynamic WasmGC `eval` compilation, Node.js reference host (`flisp.platform`). |

The x86-64 JIT selects instructions from host features, including independent POPCNT, LZCNT and BMI1 checks. Portable images check the executing CPU at startup. AVX2 requires CPUID support and enabled XMM/YMM state. The wide tier additionally requires AVX512F, DQ, BW and VL, plus opmask and full ZMM state in XCR0. Hosted images bind the feature mask at installation. Selection happens outside the hot loop. Raw baseline code requires neither AVX nor the optional scalar instructions.

### Measuring performance

Use a release build. Run `flisp bench --applications` for session grouping, batched telemetry decoding, persistent inventory snapshots and shared-message queues. The references are safe Rust compiled with the CLI; this native mode requires no C compiler. Input generation, allocation, computation, automatic GC and Rust destruction are timed. Compilation, image installation, warmup, the forced-GC live-set probe and final runtime teardown are not. Every invocation must match the reference checksum.

Each application runs two Flisp sources on the same compiler and separate persistent heaps. The first Rust implementation supplies the checksum. Additional Rust controls isolate indexing, owned splits and linked delivery storage. A source-to-source speedup is not a compiler speedup.

| Workload | Original Flisp | Optimized Flisp |
| --- | --- | --- |
| Events | Hash-indexed hit records | 256 buckets with linked 32-hit chunks in one slab. Each hit packs 51 bits of time and 13 bits of size. More than $2^{51}$ events is rejected before allocation. |
| Telemetry | Owned split fields | Parse the ID while finding the first separator, then decode from byte ranges. The batch still owns each lowercased sensor and decoded payload. |
| Inventory | Binary persistent tree, fresh empty nodes | Four-way path copying with cumulative four-SKU leaves and shared zero subtrees. Both retain 64 snapshots; Rust uses a binary `Option<Rc>` tree. |
| Multicast | Linked delivery nodes | A ring holds three references per message for at most 256 events. All 64 LIFO queues drain once per window, clearing references before slot reuse. |

The Flisp heap persists between calls. Per-run managed bytes are broken down by heap descriptor. Peak occupancy includes unreclaimed objects and starts at the post-warmup occupancy; it is not the live-set probe or the reserved nursery size. For total measured wall time $W$ and summed collection pauses $P$, the pause-only throughput ceiling is $W/(W-P)$. The residual ratio compares $W-P$ to the Rust oracle’s total wall time. It still includes allocation, write barriers and all other non-pause work; neither number predicts a different collector’s performance. Rust payload capacity growth is not an allocator trace or a measure of resident memory. Do not compare it directly to Flisp heap bytes.

The runners interleave implementations in balanced blocks after warmup. Full runs use 24 rounds. For each reported A / B throughput ratio, a value above one favors A. The order-statistic interval estimates uncertainty in the median paired ratio under independent sampling; an interval spanning one is inconclusive, not evidence of equivalence. Samples on a single machine share temperature, OS scheduling and cache state. Repeat independent runs before attributing small changes to the compiler. `--smoke` checks outputs and reporting, not speed.

### Host Requirements

- **Building `flisp`**: Rust 1.98 or newer (edition 2024, including [`NumBuffer`](https://doc.rust-lang.org/std/fmt/struct.NumBuffer.html)). Zero external crate dependencies.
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
- **Vectorization and ranges**: [LLVM VPlan](https://llvm.org/docs/VectorizationPlan.html) · [Loop vectorization and interleaving](https://llvm.org/docs/Vectorizers.html) · [Inductive range checks](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Transforms/Scalar/InductiveRangeCheckElimination.cpp) · [Scalar evolution](https://llvm.org/docs/doxygen/ScalarEvolution_8cpp_source.html) · [Value numbering](https://www.llvm.org/docs/doxygen/GVN_8cpp_source.html) · [GCC unrolling and variable expansion](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html)
- **Instruction selection and dispatch**: [Intel optimization manual](https://cdrdv2-public.intel.com/930021/248966-051-optimization-reference-manual-vol1.pdf) · [AVX2 intrinsics](https://clang.llvm.org/doxygen/avx2intrin_8h.html) · [Measured multiply throughput](https://uops.info/html-instr/VPMULUDQ_YMM_YMM_YMM.html) · [LLVM x86 feature detection](https://github.com/llvm/llvm-project/blob/main/compiler-rt/lib/builtins/cpu_model/x86.c) · [Rust x86 detection](https://doc.rust-lang.org/stable/src/std_detect/detect/os/x86.rs.html)
- **Vector targets**: [NEON intrinsics](https://arm-software.github.io/acle/neon_intrinsics/advsimd.html) · [AVX-512 feature sets](https://gcc.gnu.org/onlinedocs/gcc/x86-Options.html) · [Data alignment](https://www.intel.com/content/www/us/en/develop/articles/data-alignment-to-assist-vectorization.html)
- **Measurement**: [Interleaving](https://google.github.io/benchmark/random_interleaving.html) · [DaCapo methodology](https://www.dacapobench.org/assets/pdf/dacapo-asplos-2025-with-appendix.pdf)
- **Byte scans**: [AVX2 counting](https://blog.mattstuchlik.com/2024/07/21/fastest-memory-read.html) · [glibc search](https://github.com/bminor/glibc/blob/master/sysdeps/x86_64/multiarch/memchr-avx2.S) · [Bounded search tails](https://github.com/BurntSushi/memchr/blob/master/src/arch/generic/memchr.rs)
- **Register allocation**: [Linear scan with lifetime holes](https://ssw.jku.at/Research/Papers/Wimmer05/Wimmer05.pdf) · [LLVM spill weights](https://www.llvm.org/docs/doxygen/CalcSpillWeights_8h_source.html) · [Cranelift regalloc2](https://cfallin.org/blog/2022/06/09/cranelift-regalloc2/)
- **Wasm Call Lowering**: [V8 typed-call optimization](https://v8.dev/blog/wasm-speculative-optimizations) · [Wasm validation](https://webassembly.github.io/spec/core/appendix/algorithm.html) · [V8 signature limits](https://github.com/v8/v8/blob/main/src/wasm/wasm-limits.h)
- **Text Algorithms**: [Rust Two-Way search](https://github.com/rust-lang/rust/blob/main/library/core/src/str/pattern.rs) · [Go replacement sizing](https://go.dev/src/strings/strings.go#L1136) · [Rust radix formatting](https://github.com/rust-lang/rust/blob/main/library/core/src/fmt/num.rs)
- **Compiler, Codegen & Data Structures**: [Rust Monomorphization](https://rustc-dev-guide.rust-lang.org/backend/monomorph.html) · [Beyond Relooper (Ramsey, ICFP 2022)](https://doi.org/10.1145/3547621) · [WebAssembly GC Specification](https://webassembly.github.io/gc/core/binary/types.html) · [SRFI 231: Intervals and Generalized Arrays](https://srfi.schemers.org/srfi-231/srfi-231.html) · [CHAMP (Steindorfer & Vinju, OOPSLA 2015)](https://michael.steindorfer.name/publications/oopsla15.pdf)
