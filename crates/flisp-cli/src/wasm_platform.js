// Embedded as a CommonJS prelude by the CLI. Operation IDs are defined in
// crates/flisp-codegen/src/wasm.rs; no platform memory is needed by pure images.
function loadFlispWasm(image) {
    const compiled = new WebAssembly.Module(require('node:fs').readFileSync(image));
    if (!WebAssembly.Module.exports(compiled).some(({ name, kind }) => name === 'main' && kind === 'function')) {
        throw new Error('expected a WebAssembly main export');
    }
    return compiled;
}

function createFlispPlatform(compiled, image, args, workerCtx) {
    const fs = require('node:fs');
    const path = require('node:path');
    const { isUtf8 } = require('node:buffer');
    const imports = {};
    const platform = 'flisp.platform';
    const pageSize = 65536;
    const maxLength = 0xffffffff;
    const windows = process.platform === 'win32';
    const exitSignal = {};
    let exitCode;
    let temporaryId = 0;
    let newline;
    let executable;
    let memory;
    const instStack = [];
    const hostCbStack = [];
    let tcpState = null;
    let tcpPort = workerCtx ? workerCtx.tcpPort : null;
    let tcpReqSab = null;

    // SharedArrayBuffer channel hub & parallel Worker isolates (lazily initialized).
    // Uses a coalescing free-list allocator in `hubArena` + intrusive linked queues per channel:
    // - zero silent overwrites regardless of total bytes streamed
    // - unbounded channel capacity (no 256-slot cap)
    // - closed empty slots are reclaimed with a fresh monotonic generation counter (no ABA!)
    const MAX_CHANS = 256;
    const CHAN_HDR_BASE = 64;
    const CHAN_HDR_STRIDE = 64; // 16 Int32s per channel: [cap, closed, count, headOff, tailOff, seq, rendSeq, inUse, gen]
    const ARENA_BASE = 32768;   // 32 KiB header + channel table
    const HUB_SIZE = 16 * 1024 * 1024;
    const ARENA_SIZE = HUB_SIZE - ARENA_BASE;
    const NODE_HDR = 12;        // [nextOff: i32, payloadLen: i32, blockSize: i32] (all 4-byte aligned)
    const FREE_MIN = 16;
    let hubSab = workerCtx ? workerCtx.hubSab : null;
    let hubHdr = hubSab ? new Int32Array(hubSab, 0, 16) : null;
    let hubArena = hubSab ? new Uint8Array(hubSab, ARENA_BASE, ARENA_SIZE) : null;
    let hubArena32 = hubSab ? new Int32Array(hubSab, ARENA_BASE, ARENA_SIZE >> 2) : null;
    const activeWorkers = new Map();
    let nextWorkerHandle = 1;

    function ensureHub() {
        if (hubSab) return;
        hubSab = new SharedArrayBuffer(HUB_SIZE);
        hubHdr = new Int32Array(hubSab, 0, 16);
        hubArena = new Uint8Array(hubSab, ARENA_BASE, ARENA_SIZE);
        hubArena32 = new Int32Array(hubSab, ARENA_BASE, ARENA_SIZE >> 2);
        // hubHdr[3] = free-list head offset (0 = single initial free block spanning ARENA_SIZE, -1 = empty)
        // hubHdr[4] = monotonic channel generation counter (starts at 0; first channel gets gen = 1)
        hubHdr[3] = 0;
        hubHdr[4] = 0;
        hubArena32[0] = -1;         // nextFree = -1
        hubArena32[1] = ARENA_SIZE; // size = ARENA_SIZE
    }

    function hubLock() {
        while (Atomics.compareExchange(hubHdr, 0, 0, 1) !== 0) {
            Atomics.wait(hubHdr, 0, 1);
        }
    }

    function hubUnlock() {
        Atomics.store(hubHdr, 0, 0);
        Atomics.notify(hubHdr, 0, 1);
    }

    function decodeChanHandle(rawHandle) {
        const h = BigInt(rawHandle);
        const slot = Number(h & 0xFFFFn);
        const gen = Number((h >> 16n) & 0x7FFFFFFFn);
        if (slot < 1 || slot > MAX_CHANS || gen < 1) {
            throw ioError(`invalid shared channel handle ${rawHandle}`);
        }
        return {
            slot,
            gen,
            ch: new Int32Array(hubSab, CHAN_HDR_BASE + (slot - 1) * CHAN_HDR_STRIDE, 16),
        };
    }

    function chanSlotView(slot) {
        return new Int32Array(hubSab, CHAN_HDR_BASE + (slot - 1) * CHAN_HDR_STRIDE, 16);
    }

    function arenaAlloc(payloadLen) {
        const need = Math.max(FREE_MIN, (NODE_HDR + payloadLen + 7) & ~7);
        let prev = -1;
        let cur = hubHdr[3];
        while (cur !== -1) {
            const idx = cur >> 2;
            const next = hubArena32[idx];
            const sz = hubArena32[idx + 1];
            if (sz >= need) {
                const rem = sz - need;
                if (rem >= FREE_MIN) {
                    const split = cur + need;
                    const sIdx = split >> 2;
                    hubArena32[sIdx] = next;
                    hubArena32[sIdx + 1] = rem;
                    if (prev === -1) hubHdr[3] = split;
                    else hubArena32[prev >> 2] = split;
                    hubArena32[idx + 2] = need;
                } else {
                    if (prev === -1) hubHdr[3] = next;
                    else hubArena32[prev >> 2] = next;
                    hubArena32[idx + 2] = sz;
                }
                hubArena32[idx] = -1;
                hubArena32[idx + 1] = payloadLen;
                return cur;
            }
            prev = cur;
            cur = next;
        }
        return -1;
    }

    function arenaFree(off, blockSize) {
        // Keep free list sorted by address so adjacent blocks coalesce in O(1) at insertion.
        let prev = -1;
        let cur = hubHdr[3];
        while (cur !== -1 && cur < off) {
            prev = cur;
            cur = hubArena32[cur >> 2];
        }
        let start = off;
        let size = blockSize;
        if (cur !== -1 && start + size === cur) {
            size += hubArena32[(cur >> 2) + 1];
            cur = hubArena32[cur >> 2];
        }
        if (prev !== -1 && prev + hubArena32[(prev >> 2) + 1] === start) {
            hubArena32[(prev >> 2) + 1] += size;
            hubArena32[prev >> 2] = cur;
        } else {
            const idx = start >> 2;
            hubArena32[idx] = cur;
            hubArena32[idx + 1] = size;
            if (prev === -1) hubHdr[3] = start;
            else hubArena32[prev >> 2] = start;
        }
    }

    function ensureTcpPort() {
        if (tcpPort) return tcpPort;
        const { Worker, MessageChannel } = require('node:worker_threads');
        const workerCode = `
            const { parentPort } = require('node:worker_threads');
            const net = require('node:net');
            let nextId = 1;
            const listeners = new Map();
            const streams = new Map();

            function parseAddr(s) {
                let host, portStr;
                if (s.startsWith('[')) {
                    const close = s.indexOf(']:');
                    if (close < 0) throw new Error('invalid tcp address: ' + s);
                    host = s.slice(1, close);
                    portStr = s.slice(close + 2);
                } else {
                    const idx = s.lastIndexOf(':');
                    if (idx < 0) throw new Error('invalid tcp address: ' + s);
                    host = s.slice(0, idx) || '127.0.0.1';
                    portStr = s.slice(idx + 1);
                }
                if (!/^[0-9]+$/.test(portStr)) throw new Error('invalid tcp port: ' + s);
                const port = Number(portStr);
                if (!Number.isInteger(port) || port < 0 || port > 65535) {
                    throw new Error('tcp port out of range: ' + s);
                }
                return { host, port };
            }
            function wrapStream(sock) {
                const sid = nextId++;
                const entry = { sock, chunks: [], ended: false, err: null, waiters: [] };
                function flushWaiters() {
                    while (entry.waiters.length > 0) {
                        if (entry.chunks.length > 0) {
                            const w = entry.waiters.shift();
                            const all = Buffer.concat(entry.chunks);
                            const take = Math.min(w.max, all.length);
                            entry.chunks = take < all.length ? [all.subarray(take)] : [];
                            w.doneOk(take, all.subarray(0, take));
                        } else if (entry.err) {
                            const w = entry.waiters.shift();
                            const e = entry.err;
                            entry.err = null;
                            w.doneErr(e.message || e);
                        } else if (entry.ended) {
                            const w = entry.waiters.shift();
                            w.doneOk(0, Buffer.alloc(0));
                        } else {
                            break;
                        }
                    }
                }
                sock.on('data', (chunk) => { entry.chunks.push(chunk); flushWaiters(); });
                sock.on('end', () => { entry.ended = true; flushWaiters(); });
                sock.on('close', () => { entry.ended = true; flushWaiters(); });
                sock.on('error', (e) => { entry.err = e; entry.ended = true; flushWaiters(); });
                streams.set(sid, entry);
                return sid;
            }
            function handleReq(sab) {
                const ctrl = new Int32Array(sab, 0, 16);
                const data = new Uint8Array(sab, 64);
                function doneOk(val, buf) {
                    if (buf && buf.length > 0) {
                        const n = Math.min(buf.length, data.length);
                        data.set(buf.subarray(0, n), 0);
                        ctrl[4] = n;
                    } else {
                        ctrl[4] = val | 0;
                    }
                    Atomics.store(ctrl, 0, 2);
                    Atomics.notify(ctrl, 0);
                }
                function doneErr(msg) {
                    const b = Buffer.from(String(msg), 'utf8');
                    const n = Math.min(b.length, data.length);
                    data.set(b.subarray(0, n), 0);
                    ctrl[4] = n;
                    Atomics.store(ctrl, 0, 3);
                    Atomics.notify(ctrl, 0);
                }
                const op = ctrl[1];
                const arg0 = ctrl[2];
                const arg1 = ctrl[3];
                try {
                    if (op === 34) {
                        const addr = parseAddr(Buffer.from(data.subarray(0, arg1)).toString('utf8'));
                        const lid = nextId++;
                        const entry = { server: null, queue: [], waiters: [] };
                        const srv = net.createServer((sock) => {
                            const sid = wrapStream(sock);
                            if (entry.waiters.length > 0) { entry.waiters.shift().doneOk(sid); }
                            else entry.queue.push(sid);
                        });
                        entry.server = srv;
                        const onStartupErr = (e) => doneErr('tcp-listen: ' + e.message);
                        srv.once('error', onStartupErr);
                        srv.listen(addr.port, addr.host, () => {
                            srv.off('error', onStartupErr);
                            srv.on('error', () => {});
                            listeners.set(lid, entry);
                            doneOk(lid);
                        });
                    } else if (op === 35) {
                        const entry = listeners.get(arg0);
                        if (!entry) return doneErr('invalid tcp listener handle');
                        if (entry.queue.length > 0) return doneOk(entry.queue.shift());
                        entry.waiters.push({ doneOk, doneErr });
                    } else if (op === 36) {
                        const addr = parseAddr(Buffer.from(data.subarray(0, arg1)).toString('utf8'));
                        const sock = net.createConnection({ host: addr.host, port: addr.port });
                        let settled = false;
                        sock.once('connect', () => {
                            if (settled) return; settled = true;
                            doneOk(wrapStream(sock));
                        });
                        sock.once('error', (e) => {
                            if (settled) return; settled = true;
                            doneErr('tcp-connect: ' + e.message);
                        });
                    } else if (op === 37) {
                        const entry = streams.get(arg0);
                        if (!entry) return doneErr('invalid tcp stream handle');
                        if (arg1 <= 0) return doneOk(0, Buffer.alloc(0));
                        const max = Math.min(arg1, data.length);
                        if (entry.chunks.length > 0) {
                            const all = Buffer.concat(entry.chunks);
                            const take = Math.min(max, all.length);
                            entry.chunks = take < all.length ? [all.subarray(take)] : [];
                            return doneOk(take, all.subarray(0, take));
                        }
                        if (entry.err) {
                            const e = entry.err;
                            entry.err = null;
                            return doneErr('tcp-read: ' + (e.message || e));
                        }
                        if (entry.ended) return doneOk(0, Buffer.alloc(0));
                        entry.waiters.push({ max, doneOk, doneErr });
                    } else if (op === 38) {
                        const entry = streams.get(arg0);
                        if (!entry) return doneErr('invalid tcp stream handle');
                        const buf = Buffer.from(data.subarray(0, arg1));
                        entry.sock.write(buf, (e) => {
                            if (e) doneErr('tcp-write: ' + e.message);
                            else doneOk(buf.length);
                        });
                    } else if (op === 39) {
                        const s = streams.get(arg0);
                        if (s) { streams.delete(arg0); s.sock.destroy(); }
                        const l = listeners.get(arg0);
                        if (l) {
                            listeners.delete(arg0);
                            l.server.close();
                            while (l.waiters.length > 0) l.waiters.shift().doneErr('tcp-accept: listener closed');
                        }
                        doneOk(0);
                    }
                } catch (e) {
                    doneErr(e.message || e);
                }
            }
            function attachPort(port, workerSab) {
                port.on('message', (msg) => {
                    if (msg && msg.type === 'attach' && msg.port) {
                        attachPort(msg.port, msg.workerSab || null);
                    } else if (msg && msg.sab) {
                        handleReq(msg.sab);
                    }
                });
                if (workerSab) {
                    const wCtrl = new Int32Array(workerSab, 0, 16);
                    const wData = new Uint8Array(workerSab, 64);
                    port.on('close', () => {
                        if (Atomics.compareExchange(wCtrl, 0, 0, -1) === 0) {
                            const msg = Buffer.from('isolate worker terminated unexpectedly', 'utf8');
                            const n = Math.min(msg.length, wData.length);
                            wData.set(msg.subarray(0, n), 0);
                            Atomics.store(wCtrl, 1, n);
                            Atomics.store(wCtrl, 0, 2);
                            Atomics.notify(wCtrl, 0);
                        }
                        if (Atomics.compareExchange(wCtrl, 4, 0, 1) === 0) {
                            Atomics.notify(wCtrl, 4);
                        }
                    });
                }
            }
            attachPort(parentPort);
        `;
        const worker = new Worker(workerCode, { eval: true });
        worker.unref();
        const { port1, port2 } = new MessageChannel();
        worker.postMessage({ type: 'attach', port: port1 }, [port1]);
        tcpState = { worker };
        tcpPort = port2;
        return tcpPort;
    }
    function tcpCall(op, arg0, payloadBytes, arg1Override) {
        const port = ensureTcpPort();
        if (!tcpReqSab) tcpReqSab = new SharedArrayBuffer(2 * 1024 * 1024);
        const ctrl = new Int32Array(tcpReqSab, 0, 16);
        const data = new Uint8Array(tcpReqSab, 64);
        const len = payloadBytes ? payloadBytes.length : 0;
        if (len > data.length) throw ioError('tcp payload exceeds shared buffer');
        if (len > 0) data.set(payloadBytes, 0);
        ctrl[1] = op;
        ctrl[2] = arg0 | 0;
        ctrl[3] = arg1Override !== undefined ? (arg1Override | 0) : len;
        Atomics.store(ctrl, 0, 1);
        port.postMessage({ sab: tcpReqSab });
        while (Atomics.load(ctrl, 0) === 1) Atomics.wait(ctrl, 0, 1);
        const status = Atomics.load(ctrl, 0);
        const res = ctrl[4];
        const out = (status === 3 || op === 37) ? Buffer.from(data.subarray(0, res)) : null;
        Atomics.store(ctrl, 0, 0);
        if (status === 3) throw ioError(out.toString('utf8'));
        return { res, out };
    }

    const idHashes = new WeakMap();
    let nextIdHash = 0x9e3779b97f4a7c15n;
    function idHash(obj) {
        if (obj === null || obj === undefined) return 0n;
        let h = idHashes.get(obj);
        if (h === undefined) {
            nextIdHash = BigInt.asUintN(64, nextIdHash + 0x9e3779b97f4a7c15n);
            let z = nextIdHash;
            z = BigInt.asUintN(64, (z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n);
            z = BigInt.asUintN(64, (z ^ (z >> 27n)) * 0x94d049bb133111ebn);
            h = BigInt.asIntN(64, z ^ (z >> 31n));
            idHashes.set(obj, h);
        }
        return h;
    }

    if (WebAssembly.Module.imports(compiled).some(({ module }) => module === platform)) {
        memory = new WebAssembly.Memory({ initial: 0 });
        imports[platform] = { exchange, id_hash: idHash, memory };
    }

    class PlatformError extends Error {}

    function ioError(message) {
        return new PlatformError(`IoError: ${message}`);
    }

    function fsError(context, error) {
        // System errors and NUL in a guest-supplied path are language errors.
        // Do not translate buffer range errors or other host/engine bugs.
        if (typeof error.errno !== 'number' && error.code !== 'ERR_INVALID_ARG_VALUE') throw error;
        return ioError(`${context}: ${error.message}`);
    }

    function reserve(length) {
        const missing = length - memory.buffer.byteLength;
        if (missing > 0) {
            try {
                memory.grow(Math.ceil(missing / pageSize));
            } catch (error) {
                throw ioError(`linear memory exhausted (${error && error.message ? error.message : error})`);
            }
        }
    }

    function reply(bytes) {
        if (bytes.length > maxLength) throw new Error('Flisp platform reply exceeds wasm32 length');
        reserve(bytes.length);
        new Uint8Array(memory.buffer, 0, bytes.length).set(bytes);
        return BigInt(bytes.length);
    }

    function inputText(bytes) {
        if (!isUtf8(bytes)) throw new Error('invalid UTF-8 in Flisp platform request');
        return bytes.toString('utf8');
    }

    function canonical(file, context, subject) {
        let bytes;
        try {
            bytes = fs.realpathSync.native(file, { encoding: 'buffer' });
        } catch (error) {
            throw fsError(context, error);
        }
        if (!isUtf8(bytes)) throw ioError(`non-UTF-8 ${subject} path \`${bytes.toString('utf8')}\``);
        return bytes;
    }

    function executablePath() {
        return executable ??= canonical(image, 'resolve executable', 'executable');
    }

    function resolveFile(root, name) {
        // Do not normalize `..` or trailing separators before the filesystem
        // traverses the path: they affect symlink and regular-file semantics.
        let file = name;
        if (root && !path.isAbsolute(name) && !(windows && /^[a-z]:/i.test(name))) {
            const separator = (windows ? /[\\/]$|^[a-z]:$/i : /\/$/).test(root) ? '' : path.sep;
            file = name ? root + separator + name : root;
        }
        try {
            if (!fs.statSync(file).isFile()) return 0n;
        } catch (error) {
            if (error.code === 'ENOENT' || error.code === 'ENOTDIR') return 0n;
            throw fsError(`stat \`${file}\``, error);
        }
        return reply(canonical(file, `resolve \`${file}\``, 'source'));
    }

    function readRetry(fd, bytes, offset, length) {
        for (;;) {
            try {
                return fs.readSync(fd, bytes, offset, length, null);
            } catch (error) {
                if (error.code !== 'EINTR') throw error;
            }
        }
    }

    function readFile(file, validateUtf8 = true) {
        const tooLarge = () => ioError(`read \`${file}\`: file exceeds the packed allocation size limit`);
        try {
            const fd = fs.openSync(file, 'r');
            try {
                // Metadata is an allocation hint, not EOF. Read short chunks
                // through to EOF, including zero-size procfs files and streams.
                const hint = fs.fstatSync(fd, { bigint: true }).size;
                if (hint > BigInt(maxLength)) throw tooLarge();
                reserve(Number(hint));
                let bytes = new Uint8Array(memory.buffer);
                let length = 0;
                for (;;) {
                    const space = Math.min(bytes.length, maxLength) - length;
                    if (space !== 0) {
                        const count = readRetry(fd, bytes, length, Math.min(space, 1024 * 1024));
                        if (count === 0) break;
                        length += count;
                    } else {
                        // If the file ends exactly at capacity, don't grow just
                        // to discover EOF. Reacquire the view after memory.grow.
                        const probe = new Uint8Array(1);
                        if (readRetry(fd, probe, 0, 1) === 0) break;
                        if (length === maxLength) throw tooLarge();
                        reserve(Math.min(maxLength, Math.max(pageSize, length * 2)));
                        bytes = new Uint8Array(memory.buffer);
                        bytes[length++] = probe[0];
                    }
                }
                if (validateUtf8 && !isUtf8(bytes.subarray(0, length))) {
                    throw ioError(`read \`${file}\`: file is not valid UTF-8`);
                }
                return BigInt(length);
            } finally {
                fs.closeSync(fd);
            }
        } catch (error) {
            if (error instanceof PlatformError) throw error;
            throw fsError(`read \`${file}\``, error);
        }
    }

    // https://nodejs.org/api/fs.html#fswritesyncfd-buffer-offset-length-position
    function writeAll(fd, bytes) {
        let offset = 0;
        while (offset < bytes.length) {
            let count;
            try {
                count = fs.writeSync(fd, bytes, offset, Math.min(bytes.length - offset, 1024 * 1024), null);
            } catch (error) {
                if (error.code === 'EINTR') continue;
                throw error;
            }
            if (count === 0) throw ioError('failed to write whole buffer');
            offset += count;
        }
    }

    function print(op, bytes) {
        const fd = (op === 9 || op === 12) ? 2 : 1;
        try {
            writeAll(fd, bytes);
            if (op === 8 || op === 9) writeAll(fd, newline ??= Buffer.from('\n'));
        } catch (error) {
            if (error instanceof PlatformError) throw error;
            throw fsError(fd === 2 ? 'write stderr' : 'write stdout', error);
        }
        return 0n;
    }

    function writeFileBytes(file, bytes, append) {
        try {
            const fd = fs.openSync(file, append ? 'a' : 'w', 0o666);
            try { writeAll(fd, bytes); } finally { fs.closeSync(fd); }
            return 0n;
        } catch (error) {
            if (error instanceof PlatformError) throw error;
            throw fsError(`${append ? 'append' : 'write'} \`${file}\``, error);
        }
    }

    function publish(output, bytes, makeExecutable) {
        try {
            if (!fs.lstatSync(output).isFile()) throw ioError(`output \`${output}\` is not a regular file`);
        } catch (error) {
            if (error.code !== 'ENOENT') {
                if (error instanceof PlatformError) throw error;
                throw fsError(`inspect output \`${output}\``, error);
            }
        }
        const filename = path.basename(output);
        const basename = filename.replace(/[. ]+$/, '').toLowerCase();
        if (!basename) throw ioError(`invalid output path \`${output}\``);
        // Retain the directory spelling, including symlinks followed by '..'.
        const parent = output.slice(0, output.lastIndexOf(filename));
        let temporary;
        let fd;
        for (;;) {
            const name = `.flisp-${process.pid}-${temporaryId++}.tmp`;
            if (name === basename) continue;
            temporary = parent + name;
            try {
                // https://nodejs.org/api/fs.html#file-system-flags
                fd = fs.openSync(temporary, 'wx', 0o666);
                break;
            } catch (error) {
                if (error.code !== 'EEXIST') throw fsError(`stage output \`${output}\``, error);
            }
        }
        try {
            try {
                try {
                    writeAll(fd, bytes);
                    if (makeExecutable && !windows) {
                        const mode = fs.fstatSync(fd).mode & 0o777;
                        fs.fchmodSync(fd, mode | ((mode & 0o444) >> 2));
                    }
                } finally {
                    fs.closeSync(fd);
                }
            } catch (error) {
                if (error instanceof PlatformError) throw error;
                throw fsError(`write output \`${output}\``, error);
            }
            try {
                // Same-directory rename publishes all bytes at once.
                // https://nodejs.org/api/fs.html#fsrenamesyncoldpath-newpath
                fs.renameSync(temporary, output);
                temporary = undefined;
            } catch (error) {
                throw fsError(`publish output \`${output}\``, error);
            }
        } finally {
            if (temporary !== undefined) {
                // As in the native publisher, clean up only a temp we created
                // with exclusive open; don't obscure the original failure.
                try { fs.unlinkSync(temporary); } catch (error) {
                    if (typeof error.errno !== 'number') throw error;
                }
            }
        }
        return 0n;
    }

    function hasLiveWorkers() {
        if (workerCtx) return true;
        for (const { workerSab } of activeWorkers.values()) {
            const wCtrl = new Int32Array(workerSab, 0, 16);
            if (Atomics.load(wCtrl, 0) === 0) return true;
        }
        return false;
    }

    function spawnIsolateWorker(siteId, payloadBytes) {
        ensureHub();
        const { Worker, MessageChannel } = require('node:worker_threads');
        const sabSize = Math.max(4 * 1024 * 1024, payloadBytes.length + 65536);
        const workerSab = new SharedArrayBuffer(sabSize);
        const payloadCopy = Uint8Array.from(payloadBytes);
        const { port1: resultPort, port2: workerResultPort } = new MessageChannel();
        const workerCode = `
            const { workerData } = require('node:worker_threads');
            ${createFlispPlatform.toString()}
            const wCtrl = new Int32Array(workerData.workerSab, 0, 16);
            const wData = new Uint8Array(workerData.workerSab, 64);
            function failWorker(err) {
                if (Atomics.compareExchange(wCtrl, 0, 0, -1) === 0) {
                    const msg = Buffer.from(String(err && err.message ? err.message : err), 'utf8');
                    const n = Math.min(msg.length, wData.length);
                    wData.set(msg.subarray(0, n), 0);
                    Atomics.store(wCtrl, 1, n);
                    Atomics.store(wCtrl, 0, 2);
                    Atomics.notify(wCtrl, 0);
                }
                Atomics.store(wCtrl, 4, 1);
                Atomics.notify(wCtrl, 4);
            }
            process.on('uncaughtException', (err) => { failWorker(err); process.exit(1); });
            process.on('unhandledRejection', (err) => { failWorker(err); process.exit(1); });
            process.on('exit', (code) => {
                if (Atomics.load(wCtrl, 0) === 0) {
                    failWorker('isolate worker exited unexpectedly with code ' + code);
                }
            });
            const rt = createFlispPlatform(workerData.compiled, workerData.image, workerData.args, {
                hubSab: workerData.hubSab,
                workerSab: workerData.workerSab,
                payload: workerData.payload,
                resultPort: workerData.resultPort,
                tcpPort: workerData.tcpPort,
            });
            try {
                const inst = new WebAssembly.Instance(workerData.compiled, rt.imports);
                rt.setInstance(inst);
                const entry = inst.exports.__flisp_worker_entry;
                if (typeof entry !== 'function') {
                    throw new Error('missing __flisp_worker_entry export');
                }
                entry(BigInt(workerData.siteId));
                if (Atomics.compareExchange(wCtrl, 0, 0, -1) === 0) {
                    Atomics.store(wCtrl, 1, 0);
                    Atomics.store(wCtrl, 0, 1);
                    Atomics.notify(wCtrl, 0);
                }
            } catch (err) {
                if (err === rt.exitSignal) {
                    if (Atomics.compareExchange(wCtrl, 0, 0, -1) === 0) {
                        Atomics.store(wCtrl, 1, rt.getExitCode() & 255);
                        Atomics.store(wCtrl, 0, 3);
                        Atomics.notify(wCtrl, 0);
                    }
                } else {
                    failWorker(err);
                }
            } finally {
                workerData.resultPort.close();
                rt.cleanup();
                Atomics.store(wCtrl, 4, 1);
                Atomics.notify(wCtrl, 4);
                workerData.tcpPort.close();
            }
        `;
        // Ensure parent and all worker isolates share one TCP handle registry even when
        // TCP is initialized inside a worker before the parent touches TCP.
        const sharedTcpPort = ensureTcpPort();
        const { port1: tcpAttachPort, port2: workerTcpPort } = new MessageChannel();
        sharedTcpPort.postMessage({ type: 'attach', port: tcpAttachPort, workerSab }, [tcpAttachPort]);
        const transferList = [workerResultPort, workerTcpPort];
        const worker = new Worker(workerCode, {
            eval: true,
            workerData: {
                compiled,
                image,
                args,
                hubSab,
                workerSab,
                siteId,
                payload: payloadCopy,
                resultPort: workerResultPort,
                tcpPort: workerTcpPort,
            },
            transferList,
        });
        const wCtrl = new Int32Array(workerSab, 0, 16);
        const wData = new Uint8Array(workerSab, 64);
        function signalWorkerCrash(message) {
            if (Atomics.compareExchange(wCtrl, 0, 0, -1) === 0) {
                const msg = Buffer.from(String(message), 'utf8');
                const n = Math.min(msg.length, wData.length);
                wData.set(msg.subarray(0, n), 0);
                Atomics.store(wCtrl, 1, n);
                Atomics.store(wCtrl, 0, 2);
                Atomics.notify(wCtrl, 0);
            }
            Atomics.store(wCtrl, 4, 1); // worker exited flag
            Atomics.notify(wCtrl, 4);
        }
        worker.on('error', (err) => signalWorkerCrash(err && err.message ? err.message : err));
        worker.on('exit', (code) => signalWorkerCrash(`isolate worker exited unexpectedly with code ${code}`));
        worker.unref();
        const handle = nextWorkerHandle++;
        activeWorkers.set(handle, { worker, workerSab, resultPort });
        return BigInt(handle);
    }

    function joinIsolateWorker(handleId, waitMs = -1) {
        const entry = activeWorkers.get(handleId);
        if (!entry) throw ioError(`invalid isolate handle ${handleId}`);
        const { worker, workerSab, resultPort } = entry;
        const { receiveMessageOnPort } = require('node:worker_threads');
        const wCtrl = new Int32Array(workerSab, 0, 16);
        let st = Atomics.load(wCtrl, 0);
        if (waitMs >= 0) {
            if (st <= 0 && waitMs > 0) {
                Atomics.wait(wCtrl, 0, st, waitMs);
                st = Atomics.load(wCtrl, 0);
            }
            if (st <= 0) return reply(new Uint8Array([0]));
        } else {
            while (st <= 0) {
                Atomics.wait(wCtrl, 0, st, 50);
                st = Atomics.load(wCtrl, 0);
            }
        }
        activeWorkers.delete(handleId);
        const status = st;
        const len = Atomics.load(wCtrl, 1);
        let out;
        if (status === 4) {
            // Wait until the transferred result arrives on resultPort (or the worker has exited).
            let msg = receiveMessageOnPort(resultPort);
            let spin = 0;
            while (msg === undefined) {
                if (Atomics.load(wCtrl, 4) !== 0) {
                    msg = receiveMessageOnPort(resultPort);
                    break;
                }
                if (spin >= 32) Atomics.wait(wCtrl, 4, 0, 1);
                spin++;
                msg = receiveMessageOnPort(resultPort);
            }
            if (!msg || !msg.message) {
                resultPort.close();
                worker.terminate();
                throw ioError('isolate worker result port closed without payload');
            }
            out = Buffer.from(msg.message);
        } else {
            out = Buffer.from(new Uint8Array(workerSab, 64, status === 3 ? 0 : len));
        }
        // Wait for worker's finally { rt.cleanup(); } to finish before terminating it so
        // nested child isolates and shared ports are torn down cleanly.
        for (let waits = 0; Atomics.load(wCtrl, 4) === 0 && waits < 40; waits++) {
            Atomics.wait(wCtrl, 4, 0, 50);
        }
        resultPort.close();
        worker.terminate();
        if (status === 3) {
            exitCode = len & 255;
            throw exitSignal;
        }
        if (status === 2) throw ioError(out.toString('utf8'));
        if (waitMs >= 0) {
            const tagged = new Uint8Array(1 + out.length);
            tagged[0] = 1;
            tagged.set(out, 1);
            return reply(tagged);
        }
        return reply(out);
    }

    function exchange(op, scalar, firstLen, secondLen) {
        if (firstLen !== (firstLen | 0) || secondLen !== (secondLen | 0)) {
            throw new Error('invalid Flisp platform request lengths');
        }
        firstLen >>>= 0;
        secondLen >>>= 0;
        const length = firstLen + secondLen;
        if (length > memory.buffer.byteLength || length > maxLength) {
            throw new Error('Flisp platform request extends beyond linear memory');
        }
        if (!Number.isInteger(op) || op < 0 || op > 54 || typeof scalar !== 'bigint') {
            throw new Error('invalid Flisp platform request');
        }
        const first = () => Buffer.from(memory.buffer, 0, firstLen);
        const second = () => Buffer.from(memory.buffer, firstLen, secondLen);
        try {
            switch (op) {
                case 0: return BigInt(args.length + 1);
                case 1: {
                    const index = BigInt.asUintN(64, scalar);
                    if (index > BigInt(args.length)) {
                        throw new PlatformError(`BoundsError: index ${index} out of bounds for length ${args.length + 1}`);
                    }
                    return reply(index === 0n ? executablePath() : Buffer.from(args[Number(index) - 1]));
                }
                case 2: return reply(executablePath());
                case 3: return resolveFile(inputText(first()), inputText(second()));
                case 4: return readFile(inputText(first()));
                case 5: {
                    const value = process.env[inputText(first())];
                    return typeof value === 'string' ? reply(Buffer.from(value)) : 0n;
                }
                case 6: return publish(inputText(first()), second(), scalar !== 0n);
                case 7: case 8: case 9: case 12: return print(op, first());
                case 10:
                    exitCode = Number(scalar & 255n);
                    throw exitSignal;
                case 11: return readFile(inputText(first()), false);
                case 13: return 0n; // flush-stdout
                case 14: return writeFileBytes(inputText(first()), Buffer.from(inputText(second()), 'utf8'), false);
                case 15: return writeFileBytes(inputText(first()), second(), false);
                case 16: return writeFileBytes(inputText(first()), Buffer.from(inputText(second()), 'utf8'), true);
                case 17: return fs.existsSync(inputText(first())) ? 1n : 0n;
                case 18: {
                    const file = inputText(first());
                    try { fs.rmSync(file, { recursive: true, force: false }); return 0n; } catch (error) { throw fsError(`delete \`${file}\``, error); }
                }
                case 19: {
                    const file = inputText(first());
                    try { return fs.statSync(file, { bigint: true }).size; } catch (error) { throw fsError(`stat \`${file}\``, error); }
                }
                case 20: {
                    const dir = inputText(first());
                    try { fs.mkdirSync(dir, { recursive: true }); return 0n; } catch (error) { throw fsError(`mkdir \`${dir}\``, error); }
                }
                case 21: {
                    const p = inputText(first());
                    try { return fs.statSync(p).isDirectory() ? 1n : 0n; } catch { return 0n; }
                }
                case 22: {
                    const p = inputText(first());
                    try { return fs.statSync(p).isFile() ? 1n : 0n; } catch { return 0n; }
                }
                case 23: return reply(Buffer.from(process.cwd(), 'utf8'));
                case 24: return Object.prototype.hasOwnProperty.call(process.env, inputText(first())) ? 1n : 0n;
                case 25: {
                    process.env[inputText(first())] = inputText(second());
                    return 0n;
                }
                case 26: return process.hrtime.bigint();
                case 27: return BigInt(Date.now()) * 1000000n;
                case 28: return require('node:crypto').randomBytes(8).readBigUInt64LE(0);
                case 29: {
                    const cmd = inputText(first());
                    const cp = require('node:child_process');
                    const res = windows
                        ? cp.spawnSync('cmd.exe', ['/C', cmd], { windowsVerbatimArguments: true, maxBuffer: 256 * 1024 * 1024 })
                        : cp.spawnSync('/bin/sh', ['-c', cmd], { maxBuffer: 256 * 1024 * 1024 });
                    if (res.error) throw fsError(`process-run`, res.error);
                    if ((res.status ?? 1) !== 0) {
                        const err = res.stderr ? res.stderr.toString('utf8') : '';
                        throw ioError(`process \`${cmd}\` exited with ${res.status}: ${err}`);
                    }
                    const out = res.stdout ?? Buffer.alloc(0);
                    if (!isUtf8(out)) throw ioError(`process \`${cmd}\` produced invalid UTF-8 output`);
                    return reply(out);
                }
                case 30: {
                    const ms = Number(BigInt.asUintN(64, scalar));
                    if (workerCtx) {
                        const wCtrl = new Int32Array(workerCtx.workerSab, 0, 16);
                        if (Atomics.load(wCtrl, 2) !== 0) return 0n;
                        if (ms > 0) {
                            Atomics.wait(wCtrl, 2, 0, ms);
                        }
                    } else if (ms > 0) {
                        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
                    }
                    return 0n;
                }
                case 31: {
                    try {
                        const out = fs.readFileSync(0);
                        if (!isUtf8(out)) throw ioError('stdin-read-all: invalid UTF-8 input');
                        return reply(out);
                    } catch (error) {
                        if (error instanceof PlatformError) throw error;
                        throw fsError('stdin-read-all', error);
                    }
                }
                case 32: {
                    const chunks = [];
                    const byte = Buffer.alloc(1);
                    try {
                        for (;;) {
                            const n = readRetry(0, byte, 0, 1);
                            if (n === 0) break;
                            if (byte[0] === 10) break;
                            chunks.push(byte[0]);
                        }
                        if (chunks.length > 0 && chunks[chunks.length - 1] === 13) chunks.pop();
                        const out = Buffer.from(chunks);
                        if (!isUtf8(out)) throw ioError('read-line: invalid UTF-8 input');
                        return reply(out);
                    } catch (error) {
                        if (error instanceof PlatformError) throw error;
                        throw fsError('read-line', error);
                    }
                }
                case 33: {
                    const dir = inputText(first());
                    try {
                        const entries = fs.readdirSync(dir);
                        entries.sort();
                        return reply(Buffer.from(entries.join('\0'), 'utf8'));
                    } catch (error) {
                        throw fsError(`dir-list \`${dir}\``, error);
                    }
                }
                case 34: {
                    const addr = Buffer.from(inputText(first()), 'utf8');
                    return BigInt(tcpCall(34, 0, addr).res);
                }
                case 35: {
                    return BigInt(tcpCall(35, Number(scalar), null).res);
                }
                case 36: {
                    const addr = Buffer.from(inputText(first()), 'utf8');
                    return BigInt(tcpCall(36, 0, addr).res);
                }
                case 37: {
                    const sid = Number((BigInt.asUintN(64, scalar) >> 32n) & 0xffffffffn);
                    const max = Math.min(Number(BigInt.asUintN(64, scalar) & 0xffffffffn), 2 * 1024 * 1024 - 64);
                    const out = tcpCall(37, sid, null, max).out;
                    if (!isUtf8(out)) throw ioError('tcp-read: invalid UTF-8 input');
                    return reply(out);
                }
                case 38: {
                    const payload = Buffer.from(first());
                    const sid = Number(scalar);
                    const chunkMax = 1024 * 1024;
                    if (payload.length <= chunkMax) {
                        return BigInt(tcpCall(38, sid, payload).res);
                    }
                    let total = 0;
                    for (let off = 0; off < payload.length; off += chunkMax) {
                        total += tcpCall(38, sid, payload.subarray(off, Math.min(off + chunkMax, payload.length))).res;
                    }
                    return BigInt(total);
                }
                case 39: {
                    tcpCall(39, Number(scalar), null);
                    return 0n;
                }
                case 40: {
                    // Dynamic WasmGC module compilation & instantiation (`main()` returns i64)
                    const wasmBytes = Uint8Array.from(first());
                    try {
                        const dynMod = new WebAssembly.Module(wasmBytes);
                        const dynInst = new WebAssembly.Instance(dynMod, imports);
                        const fn = dynInst.exports.main;
                        if (typeof fn !== 'function') throw ioError('dynamic wasm module missing main export');
                        instStack.push(dynInst);
                        let ret;
                        try {
                            ret = fn();
                        } finally {
                            instStack.pop();
                        }
                        const val = typeof ret === 'bigint' ? ret : BigInt(ret ?? 0);
                        const out = Buffer.allocUnsafe(8);
                        out.writeBigInt64LE(BigInt.asIntN(64, val), 0);
                        return reply(out);
                    } catch (error) {
                        if (error === exitSignal || error instanceof PlatformError) throw error;
                        throw ioError(`wasm-instantiate: ${error.message || error}`);
                    }
                }
                case 41: return workerCtx ? 1n : 0n; // NativeIsWorkerThread
                case 42: return spawnIsolateWorker(scalar, first()); // WasmIsoSpawn
                case 43: {
                    if (scalar < 0n) {
                        const packed = -scalar;
                        return joinIsolateWorker(Number(packed >> 1n), (packed & 1n) !== 0n ? 1 : 0);
                    }
                    return joinIsolateWorker(Number(scalar), -1); // WasmIsoJoin
                }
                case 44: {
                    if (!workerCtx) throw ioError('wasm-iso-payload called outside worker');
                    return reply(workerCtx.payload);
                }
                case 45: {
                    if (!workerCtx) throw ioError('wasm-iso-result called outside worker');
                    const outBytes = first();
                    const wCtrl = new Int32Array(workerCtx.workerSab, 0, 16);
                    const wData = new Uint8Array(workerCtx.workerSab, 64);
                    if (Atomics.compareExchange(wCtrl, 0, 0, -1) === 0) {
                        if (outBytes.length <= wData.length) {
                            wData.set(outBytes, 0);
                            Atomics.store(wCtrl, 1, outBytes.length);
                            Atomics.store(wCtrl, 0, 1);
                            Atomics.notify(wCtrl, 0);
                        } else {
                            const copy = Uint8Array.from(outBytes);
                            workerCtx.resultPort.postMessage(copy, [copy.buffer]);
                            Atomics.store(wCtrl, 1, copy.byteLength);
                            Atomics.store(wCtrl, 0, 4);
                            Atomics.notify(wCtrl, 0);
                        }
                    }
                    return 0n;
                }
                case 46: {
                    // WasmChanNew(cap) -> generation-tagged chan handle `(gen << 16) | slot`
                    ensureHub();
                    hubLock();
                    let slot = 0;
                    for (let cand = 1; cand <= MAX_CHANS; cand++) {
                        const v = chanSlotView(cand);
                        if (v[7] === 0 || (v[1] !== 0 && v[2] === 0 && Atomics.load(v, 9) === 0)) {
                            slot = cand;
                            break;
                        }
                    }
                    if (slot === 0) {
                        hubUnlock();
                        throw ioError('exceeded maximum active shared channel count');
                    }
                    const gen = (hubHdr[4] + 1) & 0x7FFFFFFF;
                    if (gen === 0) {
                        hubUnlock();
                        throw ioError('exhausted shared channel generation counter');
                    }
                    if (scalar < 0n || scalar > 0x7fffffffn) {
                        hubUnlock();
                        throw ioError('channel capacity out of range');
                    }
                    hubHdr[4] = gen;
                    const ch = chanSlotView(slot);
                    Atomics.store(ch, 0, Number(scalar)); // cap (0 = rendezvous, >0 = bounded)
                    Atomics.store(ch, 1, 0);  // closed
                    Atomics.store(ch, 2, 0);  // count
                    Atomics.store(ch, 3, -1); // headOff
                    Atomics.store(ch, 4, -1); // tailOff
                    Atomics.store(ch, 5, 0);  // seq
                    Atomics.store(ch, 6, 0);  // rendSeq
                    Atomics.store(ch, 7, 1);  // inUse
                    Atomics.store(ch, 8, gen); // generation tag (prevents ABA slot reuse!)
                    Atomics.store(ch, 9, 0);  // recvWaiters
                    hubUnlock();
                    return (BigInt(gen) << 16n) | BigInt(slot);
                }
                case 47: {
                    // WasmChanSend(packed = (handle << 1) | blocking, payload) -> 0=ok, 1=full, 2=closed
                    ensureHub();
                    const { gen, ch } = decodeChanHandle(scalar >> 1n);
                    const blocking = (scalar & 1n) !== 0n;
                    const payload = Uint8Array.from(first());
                    if (NODE_HDR + payload.length > ARENA_SIZE) throw ioError('channel message exceeds shared arena');
                    const wCtrl = workerCtx ? new Int32Array(workerCtx.workerSab, 0, 16) : null;
                    for (;;) {
                        if (wCtrl && Atomics.load(wCtrl, 2) !== 0) {
                            return 4n; // TaskCancelled -> Flisp runtime raises __CANCEL_SENTINEL
                        }
                        hubLock();
                        if (Atomics.load(ch, 8) !== gen || Atomics.load(ch, 1) !== 0) {
                            hubUnlock();
                            return 2n;
                        }
                        const cap = Atomics.load(ch, 0);
                        const effCap = cap === 0 ? 1 : cap;
                        // Unbuffered (cap === 0) non-blocking try-send only succeeds when a receiver is already waiting!
                        const canSend = Atomics.load(ch, 2) < effCap && (cap !== 0 || blocking || Atomics.load(ch, 9) > 0);
                        if (canSend) {
                            const off = arenaAlloc(payload.length);
                            if (off !== -1) {
                                hubArena.set(payload, off + NODE_HDR);
                                const prevTail = Atomics.load(ch, 4);
                                if (prevTail === -1) {
                                    Atomics.store(ch, 3, off);
                                    Atomics.store(ch, 4, off);
                                } else {
                                    hubArena32[prevTail >> 2] = off;
                                    Atomics.store(ch, 4, off);
                                }
                                Atomics.store(ch, 2, Atomics.load(ch, 2) + 1);
                                Atomics.store(ch, 5, Atomics.load(ch, 5) + 1);
                                const rendBefore = Atomics.load(ch, 6);
                                Atomics.notify(ch, 5);
                                hubUnlock();
                                if (cap === 0) {
                                    if (blocking) {
                                        while (Atomics.load(ch, 8) === gen && Atomics.load(ch, 6) === rendBefore && Atomics.load(ch, 1) === 0) {
                                            if (wCtrl && Atomics.load(wCtrl, 2) !== 0) {
                                                hubLock();
                                                if (Atomics.load(ch, 8) === gen && Atomics.load(ch, 6) === rendBefore && Atomics.load(ch, 3) === off) {
                                                    const next = hubArena32[off >> 2];
                                                    const blkSize = hubArena32[(off >> 2) + 2];
                                                    Atomics.store(ch, 3, next);
                                                    if (next === -1) Atomics.store(ch, 4, -1);
                                                    Atomics.store(ch, 2, Atomics.load(ch, 2) - 1);
                                                    arenaFree(off, blkSize);
                                                    Atomics.store(ch, 5, Atomics.load(ch, 5) + 1);
                                                    Atomics.notify(ch, 5);
                                                }
                                                hubUnlock();
                                                return 4n; // TaskCancelled -> Flisp runtime raises __CANCEL_SENTINEL
                                            }
                                            Atomics.wait(ch, 6, rendBefore, 10);
                                        }
                                        if (Atomics.load(ch, 6) === rendBefore) {
                                            hubLock();
                                            let delivered = Atomics.load(ch, 8) !== gen || Atomics.load(ch, 6) !== rendBefore;
                                            if (!delivered && Atomics.load(ch, 3) === off) {
                                                const next = hubArena32[off >> 2];
                                                const blkSize = hubArena32[(off >> 2) + 2];
                                                Atomics.store(ch, 3, next);
                                                if (next === -1) Atomics.store(ch, 4, -1);
                                                Atomics.store(ch, 2, Atomics.load(ch, 2) - 1);
                                                arenaFree(off, blkSize);
                                                Atomics.store(ch, 5, Atomics.load(ch, 5) + 1);
                                                Atomics.notify(ch, 5);
                                            }
                                            hubUnlock();
                                            if (!delivered) return 2n;
                                        }
                                    } else {
                                        // Non-blocking rendezvous handoff: confirm waiting receiver actually popped the item,
                                        // otherwise retract it cleanly and report would-block (1n) so no item is stranded.
                                        for (let tries = 0; tries < 5 && Atomics.load(ch, 8) === gen && Atomics.load(ch, 6) === rendBefore && Atomics.load(ch, 1) === 0 && Atomics.load(ch, 9) > 0; tries++) {
                                            Atomics.wait(ch, 6, rendBefore, 2);
                                        }
                                        if (Atomics.load(ch, 8) === gen && Atomics.load(ch, 6) === rendBefore) {
                                            hubLock();
                                            const delivered = Atomics.load(ch, 8) !== gen || Atomics.load(ch, 6) !== rendBefore;
                                            const isClosed = Atomics.load(ch, 8) !== gen || Atomics.load(ch, 1) !== 0;
                                            if (!delivered && Atomics.load(ch, 3) === off) {
                                                const next = hubArena32[off >> 2];
                                                const blkSize = hubArena32[(off >> 2) + 2];
                                                Atomics.store(ch, 3, next);
                                                if (next === -1) Atomics.store(ch, 4, -1);
                                                Atomics.store(ch, 2, Atomics.load(ch, 2) - 1);
                                                arenaFree(off, blkSize);
                                                Atomics.store(ch, 5, Atomics.load(ch, 5) + 1);
                                                Atomics.notify(ch, 5);
                                            }
                                            hubUnlock();
                                            if (!delivered) return isClosed ? 2n : (hasLiveWorkers() ? 1n : 3n);
                                        }
                                    }
                                }
                                return 0n;
                            }
                        }
                        if (!blocking) {
                            hubUnlock();
                            return hasLiveWorkers() ? 1n : 3n;
                        }
                        const curSeq = Atomics.load(ch, 5);
                        hubUnlock();
                        Atomics.wait(ch, 5, curSeq, wCtrl ? 10 : 50);
                    }
                }
                case 48: {
                    // WasmChanRecv(packed = (handle << 2) | mode) -> [0]=empty, [2]=closed, [1, ...payload]=item
                    ensureHub();
                    const { gen, ch } = decodeChanHandle(scalar >> 2n);
                    const mode = Number(scalar & 3n); // 0=try, 1=blocking, 2=timed(1ms)
                    const wCtrl = workerCtx ? new Int32Array(workerCtx.workerSab, 0, 16) : null;
                    let registered = false;
                    for (let attempt = 0; ; attempt++) {
                        if (mode !== 0 && wCtrl && Atomics.load(wCtrl, 2) !== 0) {
                            if (registered) {
                                hubLock();
                                if (Atomics.load(ch, 8) === gen) Atomics.sub(ch, 9, 1);
                                hubUnlock();
                                registered = false;
                            }
                            return reply(new Uint8Array([4])); // TaskCancelled -> Flisp runtime raises __CANCEL_SENTINEL
                        }
                        hubLock();
                        if (Atomics.load(ch, 8) !== gen) {
                            registered = false;
                            hubUnlock();
                            return reply(new Uint8Array([2]));
                        }
                        if (Atomics.load(ch, 2) > 0) {
                            const off = Atomics.load(ch, 3);
                            const idx = off >> 2;
                            const next = hubArena32[idx];
                            const len = hubArena32[idx + 1];
                            const blkSize = hubArena32[idx + 2];
                            const out = new Uint8Array(1 + len);
                            out[0] = 1;
                            out.set(hubArena.subarray(off + NODE_HDR, off + NODE_HDR + len), 1);
                            Atomics.store(ch, 3, next);
                            if (next === -1) Atomics.store(ch, 4, -1);
                            Atomics.store(ch, 2, Atomics.load(ch, 2) - 1);
                            arenaFree(off, blkSize);
                            Atomics.store(ch, 5, Atomics.load(ch, 5) + 1);
                            Atomics.store(ch, 6, Atomics.load(ch, 6) + 1);
                            if (registered) {
                                Atomics.sub(ch, 9, 1);
                                registered = false;
                            }
                            Atomics.notify(ch, 5);
                            Atomics.notify(ch, 6);
                            hubUnlock();
                            return reply(out);
                        }
                        if (Atomics.load(ch, 1) !== 0) {
                            if (registered) {
                                Atomics.sub(ch, 9, 1);
                                registered = false;
                            }
                            hubUnlock();
                            return reply(new Uint8Array([2]));
                        }
                        if (mode === 0 || (mode === 2 && attempt > 0)) {
                            if (registered) {
                                Atomics.sub(ch, 9, 1);
                                registered = false;
                            }
                            hubUnlock();
                            return reply(new Uint8Array([hasLiveWorkers() ? 0 : 3]));
                        }
                        if (mode === 2 && !hasLiveWorkers()) {
                            if (registered) {
                                Atomics.sub(ch, 9, 1);
                                registered = false;
                            }
                            hubUnlock();
                            return reply(new Uint8Array([3]));
                        }
                        const curSeq = Atomics.load(ch, 5);
                        if (!registered) {
                            Atomics.add(ch, 9, 1);
                            registered = true;
                        }
                        hubUnlock();
                        Atomics.wait(ch, 5, curSeq, mode === 2 ? 1 : (wCtrl ? 10 : 50));
                    }
                }
                case 49: {
                    // WasmChanClose(handle) — wake waiters without falsely advancing rendSeq (ch[6])!
                    ensureHub();
                    const { gen, ch } = decodeChanHandle(scalar);
                    hubLock();
                    if (Atomics.load(ch, 8) === gen) {
                        Atomics.store(ch, 1, 1);
                        Atomics.store(ch, 5, Atomics.load(ch, 5) + 1);
                        Atomics.notify(ch, 5);
                        Atomics.notify(ch, 6);
                    }
                    hubUnlock();
                    return 0n;
                }
                case 50: {
                    // NativeThreadCancel(handle)
                    const entry = activeWorkers.get(Number(scalar));
                    if (entry) {
                        const wCtrl = new Int32Array(entry.workerSab, 0, 16);
                        Atomics.store(wCtrl, 2, 1);
                        Atomics.notify(wCtrl, 2);
                    }
                    return 0n;
                }
                case 51: {
                    // NativeThreadIsCancelled() -> Bool
                    if (!workerCtx) return 0n;
                    const wCtrl = new Int32Array(workerCtx.workerSab, 0, 16);
                    return Atomics.load(wCtrl, 2) !== 0 ? 1n : 0n;
                }
                case 52: {
                    // WasmHostCall(idx, args_encoded) -> res_encoded (invokes parent's __flisp_eval_host_cb)
                    const argsBytes = Buffer.from(first());
                    if (instStack.length < 2) throw ioError('wasm host callback invoked outside dynamic eval');
                    const curDyn = instStack.pop();
                    const parentInst = instStack[instStack.length - 1];
                    const cb = parentInst && parentInst.exports && parentInst.exports.__flisp_eval_host_cb;
                    if (typeof cb !== 'function') {
                        instStack.push(curDyn);
                        throw ioError('parent wasm module missing __flisp_eval_host_cb export');
                    }
                    const frame = { args: argsBytes, ret: null };
                    hostCbStack.push(frame);
                    try {
                        cb(BigInt(scalar));
                    } finally {
                        hostCbStack.pop();
                        instStack.push(curDyn);
                    }
                    return reply(frame.ret ?? Buffer.from('U:'));
                }
                case 53: {
                    // WasmHostArg() -> args_encoded
                    if (hostCbStack.length === 0) throw ioError('wasm-host-arg called outside host callback');
                    return reply(hostCbStack[hostCbStack.length - 1].args);
                }
                case 54: {
                    // WasmHostRet(res_encoded) -> Unit
                    if (hostCbStack.length === 0) throw ioError('wasm-host-ret called outside host callback');
                    hostCbStack[hostCbStack.length - 1].ret = Buffer.from(first());
                    return 0n;
                }
            }
        } catch (error) {
            if (!(error instanceof PlatformError)) throw error;
            return ~reply(Buffer.from(error.message));
        }
    }

    function cleanup() {
        for (const { worker, resultPort } of activeWorkers.values()) {
            if (resultPort) resultPort.close();
            worker.terminate();
        }
        activeWorkers.clear();
        if (tcpPort) {
            tcpPort.close();
            tcpPort = null;
        }
        if (tcpState) {
            tcpState.worker.terminate();
            tcpState = null;
        }
    }

    return {
        imports,
        exitSignal,
        setInstance: (inst) => { instStack.length = 0; instStack.push(inst); },
        getExitCode: () => exitCode,
        cleanup,
    };
}

function runFlispWasm(image, args) {
    const compiled = loadFlispWasm(image);
    const rt = createFlispPlatform(compiled, image, args, null);
    try {
        const inst = new WebAssembly.Instance(compiled, rt.imports);
        rt.setInstance(inst);
        const { main } = inst.exports;
        if (typeof main !== 'function' || main.length !== 0) {
            throw new Error('expected a parameterless WebAssembly main export');
        }
        const value = main();
        if (value === undefined) return 0;
        if (typeof value === 'bigint') return Number(value & 255n);
        if (Number.isInteger(value)) return value & 255;
        throw new Error('expected WebAssembly main to return Unit or an integer');
    } catch (error) {
        if (error === rt.exitSignal) return rt.getExitCode();
        throw error;
    } finally {
        rt.cleanup();
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { loadFlispWasm, runFlispWasm };
}
