# Concurrency, Systems I/O, and Standard Library

## Structured Concurrency and Parallel Isolates

Flisp provides both lightweight cooperative tasks and true parallel OS-thread / worker-thread isolates, organized around structured task scopes and typed channels.

### Task Scopes (`with-task-scope`)

`(with-task-scope (s) body...)` binds a lexically scoped, owner-only `TaskScope`:

- `(scope-spawn s thunk)` enrolls a child task in `s` and returns a `(Task T)` handle.
- On normal exit of `body`, the scope waits for every enrolled child to finish before returning the body's value.
- If any child raises an uncaught non-cancellation error, the scope cancels its remaining siblings, joins all children, and re-raises the first error at scope exit.
- If `body` raises an exception or transfers control out of the scope, the scope cancels and joins all children before propagating the original error/transfer.
- `(scope-cancel! s)` cooperatively requests cancellation of enrolled workers; `(scope-cancelled? s)` queries scope cancellation.
- Cancellation is cooperative and observed at `check-cancelled!`, `await`, `yield`, `sleep-ms`, and blocking channel operations.
- Continuations cannot capture across a `with-task-scope` boundary (a delimiter wholly inside the scope is permitted).
- Unscoped `spawn-task` (cooperative M:1 fiber) and `spawn-isolate` (parallel isolated worker) are also available when explicit lifetime management is needed.

### Typed Channels and Sendability

- `(make-channel cap)` creates a typed `(Channel T)` (unbuffered rendezvous when `cap == 0`, bounded FIFO ring when `cap > 0`).
- `channel-send!`, `channel-recv!`, and `channel-close!` communicate between fibers and parallel isolates.
- **Static & Dynamic Sendability**: Channels and `spawn-isolate` enforce sendability at compile time (including post-monomorphization on concrete instantiations) and dynamically for `Any` payloads. Primitives, strings, `BigInt`, immutable sendable records/sums, and pointer-free `FrozenBuffer`s are sendable; mutable `Cell`s, mutable `Buffer`s, continuations, environments, and closures capturing non-sendable state are rejected.
- **Target Execution Model**:
  - **x86-64 / AArch64 Linux**: M:1 cooperative scheduler + `CLONE_SETTLS` / `CLONE_CHILD_CLEARTID` futex-synchronized OS-thread isolates with per-isolate TLS Immix heaps.
  - **x86-64 Windows**: M:1 cooperative scheduler + Win32 `CreateThread` isolates synchronized with `SRWLOCK` + `CONDITION_VARIABLE` and per-isolate `TlsAlloc`/`gs:` heaps.
  - **WebAssembly (`wasm32`)**: M:1 cooperative scheduler + real `node:worker_threads` isolates sharing a compiled `WebAssembly.Module`, an atomic coalescing free-list `SharedArrayBuffer` channel hub, and unbounded `MessageChannel` result transfer (including across separately linked `.flpkg` modules).

---

## OS I/O, Filesystem, Networking, and Processes

The runtime manages files, directories, clocks, OS entropy, environment variables, subprocesses, and TCP sockets via opaque typed handles:

- **Files**: `file-read` (UTF-8 validated), `file-read-bytes` (raw bytes), `file-write`, `file-write-bytes` (preserving embedded NULs in payloads, rejecting NULs in paths, retrying `EINTR`/short I/O).
- **Directories & Paths**: Unbounded directory listing, recursive deletion, and UNC/TOCTOU-safe `std::io::ensure-dir!`.
- **Networking**: Loopback and OS TCP listeners/streams with DNS resolution (`getaddrinfo` on Windows, `/etc/resolv.conf` UDP DNS on Linux, Node.js host on `wasm32`).
- **Processes & Environment**: Command-line arguments, environment reads/overlays (`env-set!` propagated to child `execve`/`CreateProcess`), and unbounded subprocess execution.

---

## Ecosystem Policy

Write the standard library, packages, and application developer tools in Flisp. Do not wrap, vendor, link, or shell out to existing C implementations to supply their functionality. For example, implement a database client in Flisp against the database’s wire protocol rather than binding to its C client library. Interoperability through standard protocols and file formats does not require a shared binary ABI.

If Flisp lacks a necessary primitive, add the smallest language or runtime capability that exposes it and keep the library logic in Flisp. The existing Rust compiler and runtime, [required platform calls](compiler.md#foreign-calls), and C programs used for benchmark comparisons serve different roles; they are not dependencies to build the library ecosystem on.

---

## Standard Library (`stdlib/`)

Flisp ships 19 public standard library modules under `stdlib/`. A shared internal Flisp module, `std::text_internal`, checks byte counts and copies ranges for vector joins, string operations, and formatting. Replacement, padding, and templates size their UTF-8 output before filling a single packed buffer.

| Module | File | Key Highlights |
| --- | --- | --- |
| `std::core` | `stdlib/core.fl` | `Option` (`Some`/`None`), `Result` (`Ok`/`Err`), `List` (`Cons`/`Nil`), `Pair`, lazy pull-based iterators `(Iter T)`, multi-form `when-not`, core control macros. |
| `std::protocol` | `stdlib/protocol.fl` | `Eq` (`eq?`), `Hash` (`hash`, word-chunked SplitMix64/Mix13 string hashing, canonical `-0.0`/`+0.0` float hashing), `Ord` (`cmp`, IEEE 754-2019 `totalOrder` for `F32`/`F64`), `Display` (`to-string`). |
| `std::vec` | `stdlib/vec.fl` | Growable packed `(Vec T)` with amortized O(1) push and adaptive natural-run **TimSort** (`vec-sort!`, `vec-sort-by!`) featuring lazy scratch allocation (zero scratch on sorted/reverse inputs) and galloping mode. |
| `std::map` | `stdlib/map.fl` | **SwissTable-style 8-wide SWAR** `(HashMap K V)` with 1-byte H2 control groups packed 8-per-word, 87.5% load factor, triangular probing, in-place tombstone reclamation, and reentrancy-safe `hash-map-update!` and `hash-map-get-or-insert-with!`. |
| `std::collections` | `stdlib/collections.fl` | Power-of-2 bitmask `Deque`, packed min-heap `BinaryHeap`, `HashSet`, `StringBuilder`, and generic `binary-search`. |
| `std::pvec` | `stdlib/pvec.fl` | Persistent immutable 32-way bit-partitioned trie vector `(PVec T)` with O(1) amortized tail optimization and structural sharing. |
| `std::pmap` | `stdlib/pmap.fl` | Persistent immutable **CHAMP** (Compressed Hash-Array Mapped Prefix-tree) maps `(PMap K V)` and sets `(PSet T)` with dual 32-bit bitmaps, hardware `popcnt` indexing, hash-collision buckets, and $O(\min(|a|, |b|))$ set difference. |
| `std::array` | `stdlib/array.fl` | Typed multidimensional `(MDArray T)` following [SRFI 231](https://srfi.schemers.org/srfi-231/srfi-231.html): zero-copy affine `md-slice`, `md-permute`, and linear-time no-copy `md-reshape`, plus `(define-fixed-array ...)` macro for compile-time-dimensioned packed arrays. |
| `std::buffer` | `stdlib/buffer.fl` | Bulk packed numeric kernels (`sum-u64`, `sum-i64`, `byte-sum`, `byte-count`, `byte-find`, `dot-u64`) and little/big-endian binary codecs. |
| `std::string` | `stdlib/string.fl` | UTF-8 string utilities, doubling `string-repeat`, Crochemore–Perrin Two-Way search for splitting and replacement, and Reverse Boyer–Moore–Horspool `string-last-index-of`. |
| `std::math` | `stdlib/math.fl` | Constants, hyperbolic/transcendental functions (`expm1`, `log1p`, prescaled `cbrt`, split-scaled `exp2`, exact-prefix `log10`, `hypot`, `fmod`), 4-part Cody–Waite + Payne–Hanek trig reduction, exact `BigInt` binary-splitting factorial, and bit operations. |
| `std::fmt` | `stdlib/fmt.fl` | O(n) hex/binary integer formatting (`u64->hex`, `i64->hex`, `u64->bin`), `f64->fixed`, `fmt-bigint`, `fmt-kv`, `fmt-vec`, `fmt-template`. |
| `std::codecs` | `stdlib/codecs.fl` | RFC 4648 `base64` / `base64url` (strict canonical decoding), hexadecimal, and unsigned/signed LEB128 varint codecs. |
| `std::json` | `stdlib/json.fl` | RFC 8259 recursive-descent parser and serializer (`JsonVal`) with UTF-16 surrogate pairs, nesting depth limits, non-finite float rejection, and pretty-printing. |
| `std::io` | `stdlib/io.fl` | `read-lines`, `write-lines`, UNC/TOCTOU-safe recursive `ensure-dir!`, `log-info`, `log-error`. |
| `std::process` | `stdlib/process.fl` | `cli-argc`, `cli-arg`, `cli-args`, `env-lookup`, `env-get-or`, `env-present?`, `exit-process!`. |
| `std::time` | `stdlib/time.fl` | `monotonic-now-ns`, `wall-now-ns`, `elapsed-ns`, `sleep-ms!`. |
| `std::systems` | `stdlib/systems.fl` | Scoped `with-scratch` helpers (`scratch-prefix-sum`), RAII `bracket-resource`, `timed-measure-ns`, `par-pair`, `retry-n`. |
| `std::test` | `stdlib/test.fl` | Unit-testing assertions (`assert-true`, `assert-false`, `assert-eq-i64`, `assert-eq-u64`, `assert-eq-str`, `assert-eq`). |

### Lazy map entries and borrowed text

`(hash-map-get-or-insert-with! map key factory)` returns the stored value directly. A miss calls the zero-argument factory once, then probes the current table again. If the factory inserted an equal key, its entry wins. A raised error does not leave a reserved slot or undo the factory’s own mutations.

The range operations take a string owner and absolute `USize` byte offsets `[start, end)`. They reject reversed, out-of-bounds or split UTF-8 boundaries. No substring is needed to call them:

- `string-range-find-ascii` takes an additional ASCII `U8` and returns its first absolute position, or `end` if absent.
- `string-range-digits->i64` accepts nonempty ASCII digits through `I64` maximum, without a sign or whitespace. Use `string->i64` for a signed, trimmed whole string.
- `string-range-to-lower` returns an owned string, lowercasing ASCII letters and preserving other UTF-8 bytes.
- `std::codecs` exports `hex-decode-range`, which returns an owned byte buffer and rejects odd lengths and invalid hexadecimal digits.
