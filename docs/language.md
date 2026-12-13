# Flisp Language Specification

Flisp is a statically typed, compiled, Kernel-inspired Lisp. [Opus](https://github.com/yaoshiu/opus) and the [Kernel report](https://ftp.cs.wpi.edu/pub/techreports/pdf/05-07.pdf) supply the model for explicit runtime operatives, first-class lexical environments, and user-defined control forms, combined with static bidirectional type inference, row-polymorphic effects, hygienic macros, delimited multi-shot continuations, and ahead-of-time native and WebAssembly GC compilation.

Ordinary calls are eager and statically analyzable; calls that consume unevaluated syntax are explicit (`operate`). Every runtime program, REPL submission, and runtime `eval` form is compiled to native machine code or WebAssembly GC by the single Rust compiler toolchain (`flisp`), while compile-time macro transformers execute in a deterministic sandboxed expansion evaluator.

## Contents

1. [Surface Syntax and Hygienic Expansion](#1-surface-syntax-and-hygienic-expansion)
2. [Core Semantics and Lambda Lists](#2-core-semantics-and-lambda-lists)
3. [Types, Compile-Time Type Functions, and Protocols](#3-types-compile-time-type-functions-and-protocols)
4. [Effects, Pattern Matching, and Identity](#4-effects-pattern-matching-and-identity)
5. [Runtime Operatives, Environments, and `eval`](#5-runtime-operatives-environments-and-eval)
6. [Exceptions, Delimited Continuations, and Dynamic Extents](#6-exceptions-delimited-continuations-and-dynamic-extents)
7. [Modules and Imports](#7-modules-and-imports)

---

## 1. Surface Syntax and Hygienic Expansion

### Reader and Values as Code

Source files (`.fl`) are UTF-8 S-expressions. The reader recognizes identifiers, qualified identifiers (`mod::name`), lists, strings, characters, booleans (`true`, `false`), numeric literals, keywords (`:name`), and quote/syntax abbreviations. Identifiers are case-sensitive, and `$` is an ordinary identifier character. Standard forms include `fn`, `defn`, `def`, `if`, `let`, `let*`, `begin`, `loop`, `recur`, `match`, `record`, `data`, `opaque`, `deftype`, `defprotocol`, `defimpl`, `defmacro`, `vau`, and `operate`. `()` in expression position is the `Unit` value; `'()` is the empty quoted list datum.

- `Datum` represents symbols, literals, and pairs as ordinary data.
- `Syntax` adds source spans and lexical scope sets for hygienic macro expansion.
- `quote` produces a `Datum`; `syntax` and `quasisyntax` construct `Syntax`, with `unsyntax` and `unsyntax-splicing` inserting existing syntax into templates.
- Literal values and static datum graphs are stored in an immutable module constant pool.

### Hygienic Expansion

Compilation resolves identifiers and expands macros before static type checking using Flatt's scope-set model (`BindingStore`, $O(|\text{use\_scopes}|)$ lookup). A macro is an operative in the expansion environment that receives operand syntax and returns transformed syntax:

```lisp
(defmacro when (test body)
  (quasisyntax
    (if (unsyntax test)
        (begin (unsyntax body) ())
        ())))
```

- Use-site identifiers preserve their lexical scope through substitution.
- Identifiers introduced by a template receive the definition-site context plus a fresh introduction scope, so `when` always refers to core `if` even when a local binding shadows `if`.
- Primitive bindings are recognized by resolved binding identity rather than spelling; user-written macros that expand to core or intrinsic forms reach the exact same optimization passes as built-in forms.
- `(datum->syntax context datum)` copies lexical scopes and source location from `context` (retaining binding identity when `context` is a resolved identifier); `syntax->datum` strips metadata. Following [Racket's distinction](https://docs.racket-lang.org/reference/stxcmp.html), `free-identifier=?` compares resolved binding identities (or names if unresolved), while `bound-identifier=?` compares names and scope sets.
- Macro transformers run in the compiler's deterministic sandboxed expansion evaluator even when cross-compiling. Wall-clock timestamps, randomness, and network access are absent from the default expansion environment, and cyclic expansion imports are diagnosed before execution.

---

## 2. Core Semantics and Lambda Lists

The core language after expansion is lexically scoped and call-by-value, with explicit effects, representations, and control transfers:

| Core form | Semantics |
| --- | --- |
| Literal / Variable | Returns a value or resolves the binding selected during expansion. Lexical bindings are immutable. |
| `fn` | Constructs a lexical closure whose parameter, result, and effect types define its typed call shape. |
| Application | Evaluates operator then operands once each, left to right, and applies the callable. |
| `if` | Evaluates a `Bool` condition and only the chosen arm; the chosen arm inherits tail position. |
| `let` / `let*` | `let` evaluates initializers left to right in the outer scope then installs all bindings; `let*` binds sequentially. |
| `letrec` | Establishes mutually recursive bindings before constructing their closures. |
| Intrinsic | Compiler-recognized typed operation with declared memory and effect behavior. |
| Control & Reflection | Tail transfers, `raise`/`try`, `with-delimiter`/`call/cc`, `with-extent`, `operate`, and `eval`. |

Mutable state lives in explicit containers such as `(Cell T)`, `(Buffer T)`, and `(Array T N)`. Aliases to a cell observe the same stored value, including across continuation capture and multi-shot re-entry.

### Ordinary Lambda Lists

`fn` and `defn` support Common Lisp–style typed lambda lists with required parameters, `&optional`, `&rest`, and `&key` (in that order):

```lisp
(defn scale ((x I64) &optional (offset I64 0) &key (factor I64 1)) I64
  (* (+ x offset) factor))

(scale 7 :factor 6) ; => 42
```

- `(name Type default)` declares an optional or keyword parameter; an optional fourth identifier `(name Type default supplied?)` binds a `Bool` indicating whether the caller passed it.
- Supplied arguments evaluate once left to right in the caller; omitted defaults evaluate in declaration order in the callee and may reference preceding parameters.
- Keywords use `:name value`. Unknown or duplicate keywords are compile-time errors.
- Typed calls map optional and keyword slots directly to fixed ABI parameters (including indirect calls via closures).
- `&rest (args T)` packs excess positional arguments into a typed `(Buffer T)` without mixing in keyword labels or values.

### Proper Tail Calls

Proper tail calls are guaranteed across all targets, including self-recursion, mutual recursion, cross-module calls, indirect closure calls, and calls into `eval`-compiled code. Resource scopes (`with-scratch`, `with-task-scope`) and active exception/extent handlers represent outstanding work and run their exit actions before returning.

---

## 3. Types, Compile-Time Type Functions, and Protocols

### Static Type System

Flisp is statically typed with local bidirectional inference, rank-1 parametric polymorphism, and the value restriction (only syntactic values generalize). Public signatures specify parameter types, return types, generic parameters, and effects.

| Type family | Contract |
| --- | --- |
| `Bool`, `Unit`, `Never`, `Char` | Booleans, unit `()`, bottom type for non-returning expressions, and Unicode scalar values. |
| `I8`, `I16`, `I32`, `I64`, `U8`, `U16`, `U32`, `U64`, `ISize`, `USize` | Fixed-width integers. `ISize` and `USize` are 64-bit on every target. |
| `F32`, `F64`, `BigInt` | IEEE-754 binary floating point and arbitrary-precision exact integers (`123n`). |
| `String`, `Symbol`, `Datum`, `Syntax` | Immutable UTF-8 text, interned names, data as code, and scoped syntax. |
| `record`, `data`, `opaque` | Nominal product types, tagged sum ADTs, and encapsulated opaque types with selective exports. |
| `(Cell T)`, `(Buffer T)`, `(FrozenBuffer T)`, `(Slice T)`, `(ReadSlice T)` | Shared mutable cells, fixed-length mutable buffers, immutable shareable snapshots, and checked views. |
| `(Array T N)` | Fixed-length mutable packed array whose compile-time length `N` is part of its type. |
| `(ScratchSlice R T)` | Region-indexed pointer-free slice bound to a `with-scratch` scope; statically prevented from escaping. |
| `(Fn (...) Ret ! Eff)`, `Operative` | Statically typed closures and explicit runtime operatives. |
| `Environment`, `(Continuation T)`, `(Channel T)`, `(Task T)`, `TaskScope`, `Any` | First-class scopes, typed continuations, typed concurrency primitives, and explicit dynamic values. |

### Numeric Semantics

- Unsuffixed integer literals adopt their contextual integer type (defaulting to `I64`) and are range-checked at compile time; `n` marks an exact `BigInt` literal; unsuffixed floats default to `F64`. Conversions between numeric types are explicit.
- Fixed-width `+`, `-`, `*` wrap modulo the bit width; division truncates toward zero. Division by zero, signed `MIN / -1` overflow, and out-of-range shifts raise defined arithmetic errors. Checked and saturating variants are compiler-visible intrinsics.
- Floating-point ops round to nearest, ties to even, preserve signed zero and IEEE-754 comparisons, and do not silently reassociate or fuse into FMA; explicit `fma` uses hardware FMA or exact Boldo–Melquiond round-to-odd arithmetic.

### Explicit Dynamic Boundary (`Any`)

`box` converts any statically typed value to `Any`. `(try-cast T val)` returns `(Option T)` (`Some`/`None`), and `(expect T val)` raises on mismatch. Neither widens the effects of a boxed function. Generic functions and containers specialize rather than boxing: `(Vec I64)` stores unboxed packed 64-bit integers while `(Vec String)` stores GC-traced references.

### Compile-Time Type Functions (`deftype`)

`(deftype Name (params...) Body)` defines a transparent compile-time type function. Bare parameters accept types; typed value parameters such as `(n I64)` and `(b Bool)` accept compile-time constants:

```lisp
(deftype SquareMatrix (T (n I64))
  (let ((cells (* n n)))
    (Array T cells)))

(defn main () I64
  (let ((m (make-array (SquareMatrix I64 4) 0)))
    (array-set! m 15 42)
    (array-ref m 15)))
```

`deftype` supports `if`, parallel `let`, checked `I64` arithmetic (`+`, `-`, `*`, `/`, `%`), comparisons, and short-circuit `and`/`or`/`not`. Evaluations are memoized; cycles, overflow, and excessive expansion are compile-time errors. Exported `deftype` definitions serialize into `.fli` compiler interfaces with their transitive private type dependencies.

### Statically Dispatched Protocols (`defprotocol` / `defimpl`)

`defprotocol` declares a method set over a dispatch type parameter; `defimpl` implements it for concrete or parameterized types (including foreign types from other modules), checked for coherence and acyclic requirements (`E0237`):

```lisp
(defn (ordered-first (T Ord)) ((a T) (b T)) T
  (if (<= (cmp a b) 0) a b))
```

Generic calls resolve protocol methods at monomorphization time to direct calls with zero runtime vtable or dictionary overhead. `std::protocol` provides `Eq` (`eq?`), `Hash` (`hash`), `Ord` (`cmp`), and `Display` (`to-string`).

---

## 4. Effects, Pattern Matching, and Identity

### Row-Polymorphic Effects

The type checker tracks observable effect atoms: `Read`, `Write`, `Alloc`, `Io`, `Raise`, `Capture`, and `Suspend` (with `Pure` for the empty set). Function types carry concrete effect sets or polymorphic effect rows (`! e`, `! (Read | e)`, `! (e1 e2)`), checked with Simple-sub directional subtyping (`actual <= expected`) so effect-polymorphic higher-order functions remain precise without collapsing caller and callee effect variables.

Effects govern both soundness and code generation:
- Allocation-free, non-raising leaf kernels lower to unboxed native loops.
- Non-`Capture` functions stay direct-style; only `Capture`-capable paths pay for selective CPS lowering.
- Dynamic extent enter/exit hooks exclude `Capture`, `Suspend`, and `Raise` across the hook boundary.

### Exhaustive Pattern Matching (`match`)

`match` destructures nested sum variants, record fields, literals (including `BigInt`), and wildcards, with optional `:when <Bool>` guards. Usefulness and exhaustiveness checking follow [Maranget's algorithm](https://moscova.inria.fr/~maranget/papers/warn/warn.html), reporting concrete uncovered counterexamples and warning on redundant arms while compiling structural tests into shared decision trees with `Switch`/`br_table` terminators.

### Identity vs. Equality

- `identical?` tests object reference identity.
- `equal?` performs type-directed structural equality across primitives, strings, records, sums, buffers, slices, and `BigInt`.
- `identity-hash` produces an opaque hash preserved across moving GC relocations; raw memory addresses are never exposed.

---

## 5. Runtime Operatives, Environments, and `eval`

`vau` creates a first-class runtime operative binding unevaluated operand syntax and the caller-supplied `Environment`:

```lisp
(def runtime-if
  (vau (test yes no) env Any
    (if (expect Bool (eval test env))
        (eval yes env)
        (eval no env))))

(defn clamp-to-zero ((x I64)) I64
  (expect I64
    (operate runtime-if (capture-environment x)
      (< x 0) 0 x)))
```

- `(make-environment)` creates an empty dynamic environment; `env-define!` and `env-lookup` mutate and inspect its overlay.
- `(capture-environment x y ...)` exposes selected lexical bindings by identity; immutable bindings expose their values, and `Cell`/`Buffer` bindings share live storage.
- `(eval expr env)` compiles `Syntax` or `Datum` through the full optimizing `flisp` compiler in `env` and returns `Any`. Stamped identifiers may access only bindings whose lexical identity is exposed by `env`; unstamped datums resolve by name.
- When the operative and captured environment are statically known (as in `clamp-to-zero` above), the partial evaluator eliminates `operate`, `capture-environment`, and `eval` completely, compiling the call down to a single unboxed branch.

---

## 6. Exceptions, Delimited Continuations, and Dynamic Extents

- `raise` transfers control to the nearest enclosing `try` / `catch` handler (typed or catch-all `Any`). Uncaught errors report diagnostics and stack traces.
- `(with-delimiter body)` establishes a continuation prompt. `(call/cc (fn ((k (Continuation T))) ...))` captures the delimited continuation up to the nearest delimiter (or task root).
- Captured continuations are **multi-shot**: `k` may be invoked repeatedly within the same live task and active delimiter activation, observing current mutations in shared `Cell`s. Invoking an expired continuation or transferring a continuation across tasks or out of a protected scope (`with-scratch`, `with-task-scope`) raises an error.
- `(with-extent enter body exit)` attaches dynamic wind hooks. Continuation jumps unwind abandoned extents innermost-to-outermost via `exit` and rewind target extents outermost-to-innermost via `enter`, skipping the lowest common ancestor prefix.

---

## 7. Modules and Imports

Every module declares its identity, imports, and exports:

```lisp
(module my::math
  (import std::core (Option Some None))
  (export safe-div)

  (defn safe-div ((a I64) (b I64)) (Option I64) ! Alloc
    (if (= b 0) None (Some (/ a b)))))
```

- Compile-time (`import-syntax`) and runtime (`import`) dependency graphs are distinct; compile-time-only macro imports do not introduce runtime initializer dependencies.
- Module resolution resolves imports relative to the importing file and search paths (`-I`, `FLISP_PATH`, or the sibling `stdlib/` in a relocatable `flisp dist` installation).
- Separate compilation emits a private `.flpkg` object and a `.fli` compiler interface. Downstream modules can compile against `.fli` interfaces without provider `.fl` source files for concrete functions, nominal types, `deftype` functions, `defprotocol`, and concrete `defimpl`s (macros and generic function bodies still require source).
