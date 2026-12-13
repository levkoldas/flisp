# Flisp Documentation

[Design decisions](../README.md#design-decisions): Flisp controls its [private ABI and foreign calls](compiler.md#private-abi-and-binary-formats) and builds its [ecosystem in Flisp](concurrency-and-stdlib.md#ecosystem-policy) rather than on C libraries.

- **[Language Specification](language.md)** — Surface syntax, hygienic macros, core semantics, lambda lists (`&optional`/`&rest`/`&key`), types, `deftype`, protocols, row-polymorphic effects, `match`, runtime operatives (`vau`/`operate`/`eval`), delimited continuations, and modules.
- **[Compiler, Optimization & Private ABI](compiler.md)** — Workspace crates, compilation pipeline, monomorphization, operative elimination, selective CPS, SSA optimizations & SIMD vectorization, register allocation, and `.flpkg`/`.fli`/`.fljx` formats.
- **[Garbage Collection & Memory Model](gc-and-memory.md)** — Sticky-Immix generational collection, copying nursery, 32 KB/128 B mark-region blocks, large-object space, bitmap-precise roots, `with-scratch` scoped arenas, per-isolate heaps, and cross-isolate transfer slabs.
- **[Concurrency, Systems I/O & Standard Library](concurrency-and-stdlib.md)** — Structured `with-task-scope` concurrency, typed channels, static/dynamic sendability, OS I/O & TCP networking, and all 19 public `stdlib/` modules.
- **[Toolchain, Targets & Design References](toolchain-and-targets.md)** — `flisp` CLI commands, REPL, DWARF/SEH debugging, profiling, benchmarking, the 4-target matrix (`x86_64-linux`, `x86_64-windows`, `aarch64-linux`, `wasm32`), and academic references.
