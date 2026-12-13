//! Runtime-free lowering from Flisp SSA to the WebAssembly binary format.
//!
//! https://webassembly.github.io/spec/core/binary/modules.html
//! https://webassembly.github.io/spec/core/binary/instructions.html
//! https://webassembly.github.io/spec/core/binary/types.html

use crate::debug_locations::{CodeLocations, DebugSources};
use crate::dwarf::{self, AddressSize, DebugLoc, DebugType};
use flisp_common::{Fingerprint, SymbolInterner};
use flisp_ir::{
    BindingId, BlockId, DomTree, FloatWidth, FuncId, InstOp, IntWidth, Intrinsic, LoopVectorIdiom,
    PackageDebugInfo, SsaConst, SsaFunction, SsaInst, SsaModule, Terminator, Type, TypeDef,
    TypeDefKind, TypeId, ValueId,
};
use std::collections::{BTreeSet, HashMap, HashSet};

mod bigint;
mod callables;
mod control;
mod layouts;
mod object;
mod strings;
mod types;
pub use object::{WasmObject, WasmObjectInfo, inspect_wasm_object};
pub(crate) use object::link as link_objects;
use bigint::{BigIntHelper, BigIntRuntime};
use callables::{CallShape, compatible};
use object::{Function, GlobalEntry, Object, Reloc, RelocKind, padded_index};
use layouts::{Layout, Types, concrete_kind};
use strings::NumericError;
use types::{Composite, Field, named};

const I32: u8 = 0x7f;
const I64: u8 = 0x7e;
const F32: u8 = 0x7d;
const F64: u8 = 0x7c;
const V128: u8 = 0x7b;
const SIMD: u8 = 0xfd;
const EMPTY: u8 = 0x40;
const END: u8 = 0x0b;
const UNREACHABLE: u8 = 0x00;
const CALL: u8 = 0x10;
const RETURN_CALL: u8 = 0x12;
const CALL_REF: u8 = 0x14;
const RETURN_CALL_REF: u8 = 0x15;
const EQREF: u8 = 0x6d;
const BOX_TYPE: usize = 0;
const BOX_WORD: usize = 1;
const BOX_REF: usize = 2;
const BOX_NAME: usize = 3;
const EXTERNREF: u8 = 0x6f;
const EXTERN_CONVERT_ANY: u8 = 0x1b;
const REF_FUNC: u8 = 0xd2;
const REF_AS_NON_NULL: u8 = 0xd4;
const GET: u8 = 0x20;
const SET: u8 = 0x21;
const GC: u8 = 0xfb;
const STRUCT_NEW: u8 = 0x00;
const STRUCT_GET: u8 = 0x02;
const STRUCT_GET_S: u8 = 0x03;
const STRUCT_GET_U: u8 = 0x04;
const STRUCT_SET: u8 = 0x05;
const ARRAY_NEW: u8 = 0x06;
const ARRAY_NEW_DEFAULT: u8 = 0x07;
const ARRAY_NEW_DATA: u8 = 0x09;
const ARRAY_GET: u8 = 0x0b;
const ARRAY_GET_S: u8 = 0x0c;
const ARRAY_GET_U: u8 = 0x0d;
const ARRAY_SET: u8 = 0x0e;
const ARRAY_LEN: u8 = 0x0f;
const ARRAY_COPY: u8 = 0x11;
const REF_CAST: u8 = 0x16;
const STRUCT_HEAP: u8 = 0x6b;
const CODE_FIELD: usize = 0;
const I8_FIELD: u8 = 0x78;
const I16_FIELD: u8 = 0x77;
const VIEW_OWNER: usize = 0;
const VIEW_START: usize = 1;
const VIEW_LENGTH: usize = 2;
const USIZE: Type = Type::Int(IntWidth::USize);

type Result<T, E = String> = std::result::Result<T, E>;

/// Emit a closed Wasm module with no imports, exporting `main` (the SSA entry)
/// and all marked functions. Flisp's `ISize` and `USize` remain 64-bit. Direct
/// tail calls require Wasm tail calls; managed aggregates require Wasm GC.
/// Explicit exceptions and language arithmetic and range errors use a private
/// Wasm tag. Dynamic runtime services are not supported.
/// Private functions are emitted only when reachable from an export or initializer.
pub fn emit_wasm(
    module: &SsaModule, definitions: &[TypeDef], symbols: &SymbolInterner, debug: Option<DebugSources<'_>>,
) -> Result<Vec<u8>> {
    lower_module(module, definitions, symbols, debug).map_err(|err| format!("WebAssembly: {err}"))
}

/// Emit a relocatable Wasm fragment rooted at the public symbols and module
/// initializer. Calls and global accesses to unowned bindings become imports.
pub fn emit_wasm_object(
    module: &SsaModule,
    definitions: &[TypeDef],
    symbols: &SymbolInterner,
    owns: impl Fn(BindingId) -> bool,
    public_functions: &[FuncId],
    public_globals: &[(BindingId, &Type)],
    debug: Option<DebugSources<'_>>,
) -> Result<WasmObject> {
    lower_object(module, definitions, symbols, &owns, public_functions, public_globals, debug)
        .map_err(|err| format!("WebAssembly: {err}"))
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
enum WasmType {
    Scalar(u8),
    Ref(usize),
    NullableRef(usize),
    Struct,
}

impl WasmType {
    fn encode(self, out: &mut Vec<u8>, nullable: bool) {
        match self {
            Self::Scalar(kind) => out.push(kind),
            Self::Struct => out.extend([if nullable { 0x63 } else { 0x64 }, STRUCT_HEAP]),
            Self::Ref(id) => {
                out.push(if nullable { 0x63 } else { 0x64 });
                sleb(out, id as i64); // concrete heap type: positive s33, not u32
            }
            Self::NullableRef(id) => {
                out.push(0x63);
                sleb(out, id as i64);
            }
        }
    }
}

fn lower_object(
    module: &SsaModule,
    definitions: &[TypeDef],
    symbols: &SymbolInterner,
    owns: &dyn Fn(BindingId) -> bool,
    public_functions: &[FuncId],
    public_globals: &[(BindingId, &Type)],
    debug: Option<DebugSources<'_>>,
) -> Result<WasmObject> {
    let mut funcs = Functions::new(module, Some(owns))?;
    let start = module.init_func.map(|id| funcs.intern(id, None)).transpose()?;
    for &id in public_functions {
        let (_, func) = funcs.intern(id, None)?;
        if funcs.is_imported(func) {
            return Err(format!("cannot export imported function '{}'", func.name));
        }
    }
    let mut types = Types::new(definitions, symbols);
    let wrap_start = initializer_needs_wrapper(start, &mut types)?;
    let mut globals = Globals { object: Some(ObjectGlobals { owns, entries: Vec::new() }), ..Globals::default() };
    globals.init_gc_live_bytes();
    for &(id, ty) in public_globals {
        if !owns(id) {
            return Err(format!("cannot export imported global #{}", id.0));
        }
        globals.access(id, ty, false, &mut types)
            .map_err(|err| format!("global #{}: {err}", id.0))?;
    }
    let mut functions = Vec::new();
    let mut pkg_debug = PackageDebugInfo::default();
    let mut pkg_file_ids: HashMap<String, u32> = HashMap::new();
    while let Some(&pending) = funcs.pending.get(functions.len()) {
        let local_idx = functions.len();
        let entry = match pending {
            Pending::Body { func, imported, flat, .. } => {
                let (params, result) = funcs.body_signature(func, flat, &mut types)
                    .map_err(|err| format!("function '{}': {err}", func.name))?;
                let signature = types.intern(Composite::Function { params, result });
                let never = func.ret_ty == Type::Never;
                if imported {
                    Function::Imported { signature, binding: func.binding_id, never }
                } else {
                    let mut code = Vec::new();
                    let mut relocations = Vec::new();
                    let mut func_locs = debug.is_some().then(CodeLocations::default);
                    let mut emitter = FunctionEmitter::new(
                        &mut code, func, &mut funcs, &mut globals, &mut types, result, flat, func_locs.as_mut(),
                    );
                    emitter.relocations = Some(&mut relocations);
                    emitter.emit(false)
                        .map_err(|err| format!("function '{}': {err}", func.name))?;
                    if let (Some(locs), Some(dbg)) = (func_locs, debug) {
                        let single = locs.to_package_debug(dbg);
                        for mut df in single.functions {
                            df.start_offset = local_idx as u32;
                            df.end_offset = code.len() as u32;
                            for r in &mut df.rows {
                                let name = &single.files[r.file as usize];
                                r.file = *pkg_file_ids.entry(name.clone()).or_insert_with(|| {
                                    let id = pkg_debug.files.len() as u32;
                                    pkg_debug.files.push(name.clone());
                                    id
                                });
                            }
                            for inl in &mut df.inline {
                                let name = &single.files[inl.call_file as usize];
                                inl.call_file = *pkg_file_ids.entry(name.clone()).or_insert_with(|| {
                                    let id = pkg_debug.files.len() as u32;
                                    pkg_debug.files.push(name.clone());
                                    id
                                });
                            }
                            pkg_debug.functions.push(df);
                        }
                    }
                    Function::Defined { signature, code, relocations, never }
                }
            }
            Pending::Wrapper { direct, signature, params } => Function::Wrapper { direct, signature, params },
            Pending::Decimal { signature, heap } => {
                let mut code = Vec::new();
                let mut relocations = Vec::new();
                strings::emit_decimal(&mut code, Some(&mut relocations), heap);
                Function::Defined { signature, code, relocations, never: false }
            }
            Pending::NumericError { signature, heap, error, prefix, trailing } => {
                let mut code = Vec::new();
                let mut relocations = Vec::new();
                strings::emit_numeric_error(&mut code, Some(&mut relocations), heap, error, prefix, trailing);
                Function::Defined { signature, code, relocations, never: false }
            }
            Pending::BigInt { signature, helper, rt } => {
                let mut code = Vec::new();
                let mut relocations = Vec::new();
                bigint::emit_bigint_helper(helper, &mut code, Some(&mut relocations), &rt);
                Function::Defined { signature, code, relocations, never: false }
            }
            Pending::PlatformExchange { signature, heap } => {
                let mut code = Vec::new();
                let mut relocations = Vec::new();
                emit_platform_exchange(&mut code, Some(&mut relocations), heap);
                Function::Defined { signature, code, relocations, never: false }
            }
            Pending::PlatformReply { signature, heap } => {
                let mut code = Vec::new();
                let mut relocations = Vec::new();
                emit_platform_reply(&mut code, Some(&mut relocations), heap);
                Function::Defined { signature, code, relocations, never: false }
            }
            Pending::PlatformDirReply { signature, str_heap, buf_heap } => {
                let mut code = Vec::new();
                let mut relocations = Vec::new();
                emit_platform_dir_reply(&mut code, Some(&mut relocations), str_heap, buf_heap);
                Function::Defined { signature, code, relocations, never: false }
            }
            Pending::V4Simd { signature, heap, kind } => {
                let mut code = Vec::new();
                let mut relocations = Vec::new();
                emit_v4_simd_helper(&mut code, Some(&mut relocations), heap, kind);
                Function::Defined { signature, code, relocations, never: false }
            }
            Pending::TwoWaySearch { signature, heap } => {
                let mut code = Vec::new();
                let mut relocations = Vec::new();
                emit_two_way_search(&mut code, Some(&mut relocations), heap);
                Function::Defined { signature, code, relocations, never: false }
            }
            Pending::PlatformImport => unreachable!("platform import is synthesized at link time"),
            Pending::NeverBridge { .. } => unreachable!("object bridges are created at link time"),
        };
        functions.push(entry);
    }
    let initializer = if let Some((index, _)) = start {
        let index = if wrap_start {
            let signature = types.intern(Composite::Function { params: Vec::new(), result: None });
            let mut code = vec![0, CALL]; // no locals
            let relocations = vec![Reloc { offset: code.len(), kind: RelocKind::Function, index }];
            padded_index(&mut code, index);
            code.extend([0x1a, END]); // drop the initialization result
            let wrapper = functions.len();
            functions.push(Function::Defined { signature, code, relocations, never: false });
            wrapper
        } else {
            index
        };
        Some(object_index(index)?)
    } else {
        None
    };
    let function_indices = funcs.indices.into_iter().filter_map(|((id, result, flat), index)| {
        (!flat && result.is_none()).then(|| object_index(index).map(|index| (id, index)))
    }).collect::<Result<_>>()?;
    let global_indices = globals.by_id.into_iter().filter_map(|(id, global)| {
        global.index.map(|index| object_index(index).map(|index| (id, index)))
    }).collect::<Result<_>>()?;
    Ok(WasmObject {
        fragment: Object {
            types: types.table.into_graph(),
            functions,
            globals: globals.object.unwrap().entries,
        },
        functions: function_indices,
        globals: global_indices,
        initializer,
        debug: pkg_debug,
    })
}

fn object_index(index: usize) -> Result<u32> {
    u32::try_from(index).map_err(|_| "index exceeds Wasm object format".into())
}

// An SSA initializer may return its last value; a Wasm start function is [] -> [].
fn initializer_needs_wrapper(start: Option<(usize, &SsaFunction)>, types: &mut Types) -> Result<bool> {
    match start {
        Some((_, func)) if !func.params.is_empty() => {
            Err("module initializer must not take parameters".into())
        }
        Some((_, func)) => types.repr(&func.ret_ty)
            .map(|result| result.is_some())
            .map_err(|err| format!("function '{}': initializer result: {err}", func.name)),
        None => Ok(false),
    }
}

fn module_uses_platform(module: &SsaModule) -> bool {
    let by_id: HashMap<_, _> = module.functions.iter().map(|f| (f.id, f)).collect();
    let mut visited = HashSet::new();
    let mut queue = Vec::new();
    for f in &module.functions {
        if f.is_exported || module.entry_func == Some(f.id) || module.init_func == Some(f.id) {
            if visited.insert(f.id) {
                queue.push(f.id);
            }
        }
    }
    while let Some(fid) = queue.pop() {
        let Some(f) = by_id.get(&fid) else { continue };
        for b in &f.blocks {
            for inst in &b.insts {
                match &inst.op {
                    InstOp::Intrinsic { op, .. }
                        if platform_op_code(*op).is_some() || *op == Intrinsic::IdentityHash =>
                    {
                        return true;
                    }
                    InstOp::CallDirect { func, .. }
                    | InstOp::MakeClosure { func, .. }
                    | InstOp::Const(SsaConst::FuncRef(func)) => {
                        if visited.insert(*func) {
                            queue.push(*func);
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::TailCallDirect { func, .. } = b.term {
                if visited.insert(func) {
                    queue.push(func);
                }
            }
        }
    }
    false
}

fn platform_op_code(op: Intrinsic) -> Option<u32> {
    use Intrinsic::*;
    Some(match op {
        ArgsCount => 0,
        ArgsGet => 1,
        ExecutablePath => 2,
        ResolveRegularFile => 3,
        FileRead => 4,
        EnvGet => 5,
        PublishArtifact => 6,
        Print => 7,
        Println => 8,
        Eprintln => 9,
        ProcessExit => 10,
        FileReadBytes => 11,
        Eprint => 12,
        FlushStdout => 13,
        FileWrite => 14,
        FileWriteBytes => 15,
        FileAppend => 16,
        FileExists => 17,
        FileDelete => 18,
        FileSize => 19,
        DirCreate => 20,
        IsDir => 21,
        IsFile => 22,
        Cwd => 23,
        EnvHas => 24,
        EnvSet => 25,
        ClockMonotonicNs => 26,
        ClockWallNs => 27,
        EntropyU64 => 28,
        ProcRun => 29,
        SleepMs => 30,
        StdinReadAll => 31,
        ReadLine => 32,
        DirList => 33,
        TcpListen => 34,
        TcpAccept => 35,
        TcpConnect => 36,
        TcpRead => 37,
        TcpWrite => 38,
        HandleClose => 39,
        NativeJitCompile => 40,
        NativeIsWorkerThread => 41,
        WasmIsoSpawn => 42,
        WasmIsoJoin => 43,
        WasmIsoPayload => 44,
        WasmIsoResult => 45,
        WasmChanNew => 46,
        WasmChanSend => 47,
        WasmChanRecv => 48,
        WasmChanClose => 49,
        NativeThreadCancel => 50,
        NativeThreadIsCancelled => 51,
        WasmHostCall => 52,
        WasmHostArg => 53,
        WasmHostRet => 54,
        _ => return None,
    })
}

fn lower_module(
    module: &SsaModule, definitions: &[TypeDef], symbols: &SymbolInterner, debug: Option<DebugSources<'_>>,
) -> Result<Vec<u8>> {
    let mut funcs = Functions::new(module, None)?;
    let mut types = Types::new(definitions, symbols);
    let has_platform = module_uses_platform(module);
    let mut platform_import_sigs = None;
    if has_platform {
        let exchange_sig = types.intern(Composite::Function {
            params: vec![
                WasmType::Scalar(I32),
                WasmType::Scalar(I64),
                WasmType::Scalar(I32),
                WasmType::Scalar(I32),
            ],
            result: Some(WasmType::Scalar(I64)),
        });
        let id_hash_sig = types.intern(Composite::Function {
            params: vec![WasmType::Scalar(EXTERNREF)],
            result: Some(WasmType::Scalar(I64)),
        });
        funcs.pending.push(Pending::PlatformImport); // func 0: exchange
        funcs.pending.push(Pending::PlatformImport); // func 1: id_hash
        platform_import_sigs = Some((exchange_sig, id_hash_sig));
    }
    let entry = module.entry_func.map(|id| funcs.intern(id, None)).transpose()?;
    let start = module.init_func.map(|id| funcs.intern(id, None)).transpose()?;
    let mut function_types = Vec::new();
    let mut exports = Vec::new();
    let mut export_names = HashSet::new();
    for func in &module.functions {
        if func.is_exported || module.entry_func == Some(func.id) {
            let (i, _) = funcs.intern(func.id, None)?;
            if !export_names.insert(func.name.as_str()) {
                return Err(format!("duplicate export '{}'", func.name));
            }
            bytes(&mut exports, func.name.as_bytes());
            index(&mut exports, 0, i); // function export
        }
    }
    if let Some((i, func)) = entry
        && func.name != "main"
    {
        if !export_names.insert("main") {
            return Err("entry point conflicts with the 'main' export".into());
        }
        bytes(&mut exports, b"main");
        index(&mut exports, 0, i);
    }

    let wrap_start = initializer_needs_wrapper(start, &mut types)?;
    let mut globals = Globals::default();
    if module_uses_gc_live_bytes(module) {
        globals.init_gc_live_bytes();
    }
    let mut code = Vec::new();
    let mut body = Vec::new();
    let mut locations = debug.is_some().then(CodeLocations::default);
    let mut next = 0;
    // Calls discovered in reachable blocks append previously unseen callees.
    while let Some(&pending) = funcs.pending.get(next) {
        next += 1;
        body.clear();
        let signature = match pending {
            Pending::Body { func, never_result, flat, .. } => {
                let (params, result) = funcs.body_signature(func, flat, &mut types)
                    .map_err(|err| format!("function '{}': {err}", func.name))?;
                let wasm_result = result.or(never_result);
                let signature = types.intern(Composite::Function { params, result: wasm_result });
                let exposed = never_result.is_none() && (func.is_exported || module.entry_func == Some(func.id));
                FunctionEmitter::new(&mut body, func, &mut funcs, &mut globals, &mut types, wasm_result, flat, locations.as_mut())
                    .emit(exposed)
                    .map_err(|err| format!("function '{}': {err}", func.name))?;
                if let Some(locations) = &mut locations {
                    locations.rebase_last_function(code.len() + uleb_size(body.len()));
                }
                signature
            }
            Pending::Wrapper { direct, signature, params } => {
                emit_callable_wrapper(&mut body, direct, params);
                signature
            }
            Pending::NeverBridge { signature, target, params } => {
                emit_never_bridge(&mut body, target, params);
                signature
            }
            Pending::Decimal { signature, heap } => {
                strings::emit_decimal(&mut body, None, heap);
                signature
            }
            Pending::NumericError { signature, heap, error, prefix, trailing } => {
                strings::emit_numeric_error(&mut body, None, heap, error, prefix, trailing);
                signature
            }
            Pending::BigInt { signature, helper, rt } => {
                bigint::emit_bigint_helper(helper, &mut body, None, &rt);
                signature
            }
            Pending::PlatformImport => continue,
            Pending::PlatformExchange { signature, heap } => {
                emit_platform_exchange(&mut body, None, heap);
                signature
            }
            Pending::PlatformReply { signature, heap } => {
                emit_platform_reply(&mut body, None, heap);
                signature
            }
            Pending::PlatformDirReply { signature, str_heap, buf_heap } => {
                emit_platform_dir_reply(&mut body, None, str_heap, buf_heap);
                signature
            }
            Pending::V4Simd { signature, heap, kind } => {
                emit_v4_simd_helper(&mut body, None, heap, kind);
                signature
            }
            Pending::TwoWaySearch { signature, heap } => {
                emit_two_way_search(&mut body, None, heap);
                signature
            }
        };
        uleb(&mut function_types, signature);
        bytes(&mut code, &body);
    }
    let need_start = wrap_start || !globals.literals.is_empty() || !globals.bigint_literals.is_empty();
    let imported_funcs = if has_platform { 2 } else { 0 };
    let function_count = (next - imported_funcs) + usize::from(need_start);
    let mut data = LiteralData::default();
    let startup = if need_start {
        uleb(&mut function_types, types.intern(Composite::Function { params: Vec::new(), result: None }));
        body.clear();
        body.push(0); // no locals
        for &(ty, text, global) in &globals.literal_order {
            data.initialize(&mut body, ty, text, global);
        }
        for (bigint_heap, limbs_heap, sign, limbs, global) in &globals.bigint_literal_order {
            data.initialize_bigint(&mut body, *bigint_heap, *limbs_heap, *sign, limbs, *global);
        }
        if let Some((i, _)) = start {
            index(&mut body, CALL, i);
            if wrap_start { body.push(0x1a); }
        }
        body.push(END);
        bytes(&mut code, &body);
        Some(next)
    } else {
        start.map(|(i, _)| i)
    };

    let mut out = b"\0asm\x01\0\0\0".to_vec();
    types.table.into_graph().write(&mut out);
    if let Some((exchange_sig, id_hash_sig)) = platform_import_sigs {
        let mut imports_sec = Vec::new();
        // Import 0: flisp.platform.exchange (func)
        bytes(&mut imports_sec, b"flisp.platform");
        bytes(&mut imports_sec, b"exchange");
        imports_sec.push(0x00); // func import
        uleb(&mut imports_sec, exchange_sig);
        // Import 1: flisp.platform.id_hash (func)
        bytes(&mut imports_sec, b"flisp.platform");
        bytes(&mut imports_sec, b"id_hash");
        imports_sec.push(0x00); // func import
        uleb(&mut imports_sec, id_hash_sig);
        // Import 2: flisp.platform.memory (memory min=0)
        bytes(&mut imports_sec, b"flisp.platform");
        bytes(&mut imports_sec, b"memory");
        imports_sec.extend([0x02, 0x00, 0x00]); // mem import, limits: min=0
        vector_section(&mut out, 2, 3, &imports_sec);
    }
    vector_section(&mut out, 3, function_count, &function_types);
    write_exception_tag(&mut out, globals.exception_signature);
    globals.finish(&mut out)?;
    vector_section(&mut out, 7, export_names.len(), &exports);
    if let Some(i) = startup {
        body.clear();
        uleb(&mut body, i);
        index(&mut out, 8, body.len());
        out.extend_from_slice(&body);
    }
    write_function_refs(&mut out, &mut body, funcs.references);
    data.write_count(&mut out);
    vector_section(&mut out, 10, function_count, &code);
    data.write_section(&mut out);
    if let (Some(locations), Some(debug)) = (locations, debug) {
        let count_size = uleb_size(function_count);
        let sections = locations.with_resolved(count_size, debug, |sequences| {
            // Wasm tool conventions: code addresses are relative to the Code
            // section payload, including the function-vector count and sizes.
            dwarf::encode(sequences, 0, count_size + code.len(), 1, AddressSize::Bits32)
        });
        if let Some(sections) = sections {
            for (name, contents) in sections.sections() {
                index(&mut out, 0, uleb_size(name.len()) + name.len() + contents.len());
                bytes(&mut out, name.as_bytes());
                out.extend_from_slice(contents);
            }
        }
    }
    Ok(out)
}

fn int_repr(width: IntWidth) -> u8 {
    if width.bits() == 64 { I64 } else { I32 }
}

fn int_limits(width: IntWidth) -> (i64, i64) {
    if width.is_signed() {
        let max = ((1_u64 << (width.bits() - 1)) - 1) as i64;
        (!max, max)
    } else {
        (0, (u64::MAX >> (64 - width.bits())) as i64)
    }
}

fn uleb(out: &mut Vec<u8>, mut value: usize) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        out.push(byte | if value == 0 { 0 } else { 0x80 });
        if value == 0 {
            break;
        }
    }
}

fn uleb_size(value: usize) -> usize {
    (usize::BITS - value.leading_zeros()).div_ceil(7).max(1) as usize
}

fn sleb(out: &mut Vec<u8>, mut value: i64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        let last = (value == 0 && byte & 0x40 == 0) || (value == -1 && byte & 0x40 != 0);
        out.push(byte | if last { 0 } else { 0x80 });
        if last {
            break;
        }
    }
}

fn index(out: &mut Vec<u8>, opcode: u8, i: usize) {
    out.push(opcode);
    uleb(out, i);
}

fn bytes(out: &mut Vec<u8>, data: &[u8]) {
    uleb(out, data.len());
    out.extend_from_slice(data);
}

fn vector_section(out: &mut Vec<u8>, id: u8, count: usize, data: &[u8]) {
    if count != 0 {
        index(out, id, uleb_size(count) + data.len());
        uleb(out, count);
        out.extend_from_slice(data);
    }
}

fn write_function_refs(out: &mut Vec<u8>, scratch: &mut Vec<u8>, references: BTreeSet<usize>) {
    if references.is_empty() { return; }
    scratch.clear();
    scratch.extend([3, 0]); // declarative function indices, no table
    uleb(scratch, references.len());
    for i in references { uleb(scratch, i); }
    vector_section(out, 9, 1, scratch);
}

fn emit_platform_exchange(out: &mut Vec<u8>, mut relocs: Option<&mut Vec<Reloc>>, heap: usize) {
    // Params: 0=op(i32), 1=scalar(i64), 2=first(ref $bytes), 3=second(ref $bytes) -> i64
    // Locals: 4=len1(i32), 5=len2(i32), 6=total(i32), 7=pages(i32), 8=i(i32)
    out.extend([1, 5, I32]);
    index(out, GET, 2);
    out.extend([GC, ARRAY_LEN]);
    index(out, 0x22, 4);
    index(out, GET, 3);
    out.extend([GC, ARRAY_LEN]);
    index(out, 0x22, 5);
    out.push(0x6a); // total = len1 + len2
    index(out, 0x22, 6);
    // Grow linear memory if total > memory.size * 65536
    out.extend([0x04, EMPTY]);
    index(out, GET, 6);
    int_const(out, I32, 1);
    out.push(0x6b);
    int_const(out, I32, 16);
    out.push(0x76); // (total - 1) >>> 16
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, 0x22, 7); // needed pages
    out.extend([0x3f, 0x00, 0x4b, 0x04, EMPTY]); // memory.size 0; gt_u; if
    index(out, GET, 7);
    out.extend([0x3f, 0x00, 0x6b, 0x40, 0x00]); // memory.grow (pages - cur_pages)
    int_const(out, I32, -1);
    out.extend([0x46, 0x04, EMPTY, UNREACHABLE, END, END, END]); // trap cleanly if memory.grow fails (-1)
    // Copy first[0..len1] to mem[0..len1]
    int_const(out, I32, 0);
    index(out, SET, 8);
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 8);
    index(out, GET, 4);
    out.extend([0x4f, 0x0d, 1]);
    index(out, GET, 8);
    index(out, GET, 2);
    index(out, GET, 8);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    out.extend([0x3a, 0x00, 0x00]); // i32.store8
    index(out, GET, 8);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 8);
    out.extend([0x0c, 0, END, END]);
    // Copy second[0..len2] to mem[len1..total]
    int_const(out, I32, 0);
    index(out, SET, 8);
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 8);
    index(out, GET, 5);
    out.extend([0x4f, 0x0d, 1]);
    index(out, GET, 4);
    index(out, GET, 8);
    out.push(0x6a);
    index(out, GET, 3);
    index(out, GET, 8);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    out.extend([0x3a, 0x00, 0x00]);
    index(out, GET, 8);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 8);
    out.extend([0x0c, 0, END, END]);
    // Call import 0: flisp.platform.exchange(op, scalar, len1, len2)
    index(out, GET, 0);
    index(out, GET, 1);
    index(out, GET, 4);
    index(out, GET, 5);
    out.push(CALL);
    write_reloc_index(out, relocs, RelocKind::PlatformExchange, 0);
    out.push(END);
}

/// Crochemore–Perrin Two-Way string search (`O(n+m)` worst-case time, `O(1)` space):
/// `(hay: (ref $bytes), needle: (ref $bytes)) -> i64` (0-based byte offset, or `-1`).
fn emit_two_way_search(out: &mut Vec<u8>, mut relocs: Option<&mut Vec<Reloc>>, heap: usize) {
    // Params: 0=hay, 1=needle
    // Locals (17 x i32):
    //   2=n, 3=m, 4=ell1, 5=p1, 6=ell2, 7=p2,
    //   8=ms, 9=j, 10=k, 11=p, 12=a, 13=b,
    //   14=ell, 15=per, 16=pos, 17=mem, 18=periodic
    out.extend([1, 17, I32]);
    // m = needle.len, n = hay.len
    index(out, GET, 1);
    out.extend([GC, ARRAY_LEN]);
    index(out, 0x22, 3); // m
    out.extend([0x45, 0x04, EMPTY]); // if m == 0 -> return 0
    int_const(out, I64, 0);
    out.extend([0x0f, END]);
    index(out, GET, 0);
    out.extend([GC, ARRAY_LEN]);
    index(out, 0x22, 2); // n
    index(out, GET, 3);
    out.extend([0x49, 0x04, EMPTY]); // if n < m (lt_u) -> return -1
    int_const(out, I64, -1);
    out.extend([0x0f, END]);

    // Fast path for m == 1: linear byte scan
    index(out, GET, 3);
    int_const(out, I32, 1);
    out.extend([0x46, 0x04, EMPTY]); // if m == 1
    index(out, GET, 1);
    int_const(out, I32, 0);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, SET, 12); // a = needle[0]
    int_const(out, I32, 0);
    index(out, SET, 16); // pos = 0
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 16);
    index(out, GET, 2);
    out.extend([0x4f, 0x0d, 1]); // pos >= n -> break
    index(out, GET, 0);
    index(out, GET, 16);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, GET, 12);
    out.extend([0x46, 0x04, EMPTY]);
    index(out, GET, 16);
    out.extend([0xad, 0x0f, END]); // return pos as i64
    index(out, GET, 16);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 16);
    out.extend([0x0c, 0, END, END]);
    int_const(out, I64, -1);
    out.extend([0x0f, END]);

    // Maximal suffix helper emitted twice: normal (cmp_op = 0x49 lt_u -> ell1/p1) and reversed (0x4b gt_u -> ell2/p2)
    for (cmp_op, dst_ell, dst_p) in [(0x49u8, 4usize, 5usize), (0x4bu8, 6usize, 7usize)] {
        int_const(out, I32, -1);
        index(out, SET, 8); // ms = -1
        int_const(out, I32, 0);
        index(out, SET, 9); // j = 0
        int_const(out, I32, 1);
        index(out, SET, 10); // k = 1
        int_const(out, I32, 1);
        index(out, SET, 11); // p = 1
        out.extend([0x02, EMPTY, 0x03, EMPTY]);
        index(out, GET, 9);
        index(out, GET, 10);
        out.push(0x6a); // j + k
        index(out, GET, 3);
        out.extend([0x4e, 0x0d, 1]); // (j + k) >=_s m -> break
        index(out, GET, 1);
        index(out, GET, 9);
        index(out, GET, 10);
        out.push(0x6a);
        out.extend([GC, ARRAY_GET_U]);
        write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
        index(out, SET, 12); // a = needle[j + k]
        index(out, GET, 1);
        index(out, GET, 8);
        index(out, GET, 10);
        out.push(0x6a);
        out.extend([GC, ARRAY_GET_U]);
        write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
        index(out, SET, 13); // b = needle[ms + k]
        index(out, GET, 12);
        index(out, GET, 13);
        out.extend([cmp_op, 0x04, EMPTY]); // if a < b (or a > b)
        index(out, GET, 9);
        index(out, GET, 10);
        out.push(0x6a);
        index(out, 0x22, 9); // j += k
        index(out, GET, 8);
        out.push(0x6b);
        index(out, SET, 11); // p = j - ms
        int_const(out, I32, 1);
        index(out, SET, 10); // k = 1
        out.push(0x05); // else
        index(out, GET, 12);
        index(out, GET, 13);
        out.extend([0x46, 0x04, EMPTY]); // if a == b
        index(out, GET, 10);
        index(out, GET, 11);
        out.extend([0x47, 0x04, EMPTY]); // if k != p
        index(out, GET, 10);
        int_const(out, I32, 1);
        out.push(0x6a);
        index(out, SET, 10); // k += 1
        out.push(0x05);
        index(out, GET, 9);
        index(out, GET, 11);
        out.push(0x6a);
        index(out, SET, 9); // j += p
        int_const(out, I32, 1);
        index(out, SET, 10); // k = 1
        out.push(END);
        out.push(0x05); // else (a > b or a < b)
        index(out, GET, 9);
        index(out, 0x22, 8); // ms = j
        int_const(out, I32, 1);
        out.push(0x6a);
        index(out, SET, 9); // j = ms + 1
        int_const(out, I32, 1);
        index(out, SET, 10); // k = 1
        int_const(out, I32, 1);
        index(out, SET, 11); // p = 1
        out.extend([END, END]); // end a==b, end cmp
        out.extend([0x0c, 0, END, END]); // continue loop
        index(out, GET, 8);
        int_const(out, I32, 1);
        out.push(0x6a);
        index(out, SET, dst_ell); // dst_ell = ms + 1
        index(out, GET, 11);
        index(out, SET, dst_p); // dst_p = p
    }

    // Choose critical factorization: (ell, per) = (ell1 > ell2) ? (ell1, p1) : (ell2, p2)
    index(out, GET, 4);
    index(out, GET, 6);
    out.extend([0x4a, 0x04, EMPTY]); // ell1 >_s ell2
    index(out, GET, 4);
    index(out, SET, 14);
    index(out, GET, 5);
    index(out, SET, 15);
    out.push(0x05);
    index(out, GET, 6);
    index(out, SET, 14);
    index(out, GET, 7);
    index(out, SET, 15);
    out.push(END);

    // Check periodicity: periodic = (ell <= m / 2 && ell + per <= m && needle[0..ell] == needle[per..per+ell])
    int_const(out, I32, 0);
    index(out, SET, 18); // periodic = 0
    index(out, GET, 14);
    index(out, GET, 3);
    int_const(out, I32, 1);
    out.push(0x76); // m >>> 1
    out.push(0x4d); // ell <=_u m/2
    index(out, GET, 14);
    index(out, GET, 15);
    out.push(0x6a);
    index(out, GET, 3);
    out.push(0x4d); // ell + per <=_u m
    out.extend([0x71, 0x04, EMPTY]); // &&; if
    int_const(out, I32, 1);
    index(out, SET, 18);
    int_const(out, I32, 0);
    index(out, SET, 8); // i = 0
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 8);
    index(out, GET, 14);
    out.extend([0x4f, 0x0d, 1]); // i >= ell -> break
    index(out, GET, 1);
    index(out, GET, 8);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, GET, 1);
    index(out, GET, 15);
    index(out, GET, 8);
    out.push(0x6a);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    out.extend([0x47, 0x04, EMPTY]); // mismatch -> periodic = 0; break
    int_const(out, I32, 0);
    index(out, SET, 18);
    out.extend([0x0c, 2, END]);
    index(out, GET, 8);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 8);
    out.extend([0x0c, 0, END, END, END]);

    // Search phase: limit = n - m (stored in local 2)
    index(out, GET, 2);
    index(out, GET, 3);
    out.push(0x6b);
    index(out, SET, 2); // n - m
    int_const(out, I32, 0);
    index(out, SET, 16); // pos = 0

    index(out, GET, 18);
    out.extend([0x04, EMPTY]); // if periodic (Case A)
    int_const(out, I32, 0);
    index(out, SET, 17); // mem = 0
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 16);
    index(out, GET, 2);
    out.extend([0x4b, 0x0d, 1]); // pos >_u (n - m) -> break
    // i = max(ell, mem)
    index(out, GET, 14);
    index(out, GET, 17);
    index(out, GET, 14);
    index(out, GET, 17);
    out.extend([0x4a, 0x1b]); // select
    index(out, SET, 8);
    // Right-half scan: while i < m && needle[i] == hay[pos + i]: i += 1
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 8);
    index(out, GET, 3);
    out.extend([0x4f, 0x0d, 1]);
    index(out, GET, 1);
    index(out, GET, 8);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, GET, 0);
    index(out, GET, 16);
    index(out, GET, 8);
    out.push(0x6a);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    out.extend([0x47, 0x0d, 1]);
    index(out, GET, 8);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 8);
    out.extend([0x0c, 0, END, END]);
    // if i >= m
    index(out, GET, 8);
    index(out, GET, 3);
    out.extend([0x4f, 0x04, EMPTY]);
    // Left-half scan: i = ell; while i > mem && needle[i-1] == hay[pos+i-1]: i -= 1
    index(out, GET, 14);
    index(out, SET, 8);
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 8);
    index(out, GET, 17);
    out.extend([0x4d, 0x0d, 1]); // i <=_u mem -> break
    index(out, GET, 1);
    index(out, GET, 8);
    int_const(out, I32, 1);
    out.push(0x6b);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, GET, 0);
    index(out, GET, 16);
    index(out, GET, 8);
    out.push(0x6a);
    int_const(out, I32, 1);
    out.push(0x6b);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    out.extend([0x47, 0x0d, 1]);
    index(out, GET, 8);
    int_const(out, I32, 1);
    out.push(0x6b);
    index(out, SET, 8);
    out.extend([0x0c, 0, END, END]);
    // if i <= mem -> MATCH!
    index(out, GET, 8);
    index(out, GET, 17);
    out.extend([0x4d, 0x04, EMPTY]);
    index(out, GET, 16);
    out.extend([0xad, 0x0f, END]); // return pos as i64
    // pos += per; mem = m - per
    index(out, GET, 16);
    index(out, GET, 15);
    out.push(0x6a);
    index(out, SET, 16);
    index(out, GET, 3);
    index(out, GET, 15);
    out.push(0x6b);
    index(out, SET, 17);
    out.push(0x05); // else right-half mismatch: pos += i - ell + 1; mem = 0
    index(out, GET, 16);
    index(out, GET, 8);
    index(out, GET, 14);
    out.push(0x6b);
    int_const(out, I32, 1);
    out.extend([0x6a, 0x6a]);
    index(out, SET, 16);
    int_const(out, I32, 0);
    index(out, SET, 17);
    out.push(END);
    out.extend([0x0c, 0, END, END]);

    out.push(0x05); // else !periodic (Case B)
    // per = max(ell, m - ell) + 1
    index(out, GET, 14);
    index(out, GET, 3);
    index(out, GET, 14);
    out.push(0x6b);
    index(out, GET, 14);
    index(out, GET, 3);
    index(out, GET, 14);
    out.push(0x6b);
    out.extend([0x4a, 0x1b]);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 15);
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 16);
    index(out, GET, 2);
    out.extend([0x4b, 0x0d, 1]); // pos >_u (n - m) -> break
    index(out, GET, 14);
    index(out, SET, 8); // i = ell
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 8);
    index(out, GET, 3);
    out.extend([0x4f, 0x0d, 1]);
    index(out, GET, 1);
    index(out, GET, 8);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, GET, 0);
    index(out, GET, 16);
    index(out, GET, 8);
    out.push(0x6a);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    out.extend([0x47, 0x0d, 1]);
    index(out, GET, 8);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 8);
    out.extend([0x0c, 0, END, END]);
    index(out, GET, 8);
    index(out, GET, 3);
    out.extend([0x4f, 0x04, EMPTY]);
    index(out, GET, 14);
    index(out, SET, 8);
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 8);
    out.extend([0x45, 0x0d, 1]); // i == 0 -> break
    index(out, GET, 1);
    index(out, GET, 8);
    int_const(out, I32, 1);
    out.push(0x6b);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, GET, 0);
    index(out, GET, 16);
    index(out, GET, 8);
    out.push(0x6a);
    int_const(out, I32, 1);
    out.push(0x6b);
    out.extend([GC, ARRAY_GET_U]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    out.extend([0x47, 0x0d, 1]);
    index(out, GET, 8);
    int_const(out, I32, 1);
    out.push(0x6b);
    index(out, SET, 8);
    out.extend([0x0c, 0, END, END]);
    index(out, GET, 8);
    out.extend([0x45, 0x04, EMPTY]);
    index(out, GET, 16);
    out.extend([0xad, 0x0f, END]); // return pos as i64
    index(out, GET, 16);
    index(out, GET, 15);
    out.push(0x6a);
    index(out, SET, 16); // pos += per
    out.push(0x05);
    index(out, GET, 16);
    index(out, GET, 8);
    index(out, GET, 14);
    out.push(0x6b);
    int_const(out, I32, 1);
    out.extend([0x6a, 0x6a]);
    index(out, SET, 16); // pos += i - ell + 1
    out.push(END);
    out.extend([0x0c, 0, END, END]);
    out.push(END); // end periodic if

    int_const(out, I64, -1);
    out.push(END);
}

fn emit_platform_reply(out: &mut Vec<u8>, mut relocs: Option<&mut Vec<Reloc>>, heap: usize) {
    // Param: 0=len(i64) -> (ref $bytes)
    // Locals: 1=n(i32), 2=i(i32), 3=dst(ref null $bytes)
    out.extend([2, 2, I32, 1, 0x63]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeSigned, heap);
    index(out, GET, 0);
    out.push(0xa7);
    index(out, 0x22, 1);
    out.extend([GC, ARRAY_NEW_DEFAULT]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, SET, 3);
    int_const(out, I32, 0);
    index(out, SET, 2);
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 2);
    index(out, GET, 1);
    out.extend([0x4f, 0x0d, 1]);
    index(out, GET, 3);
    index(out, GET, 2);
    index(out, GET, 2);
    out.extend([0x2d, 0x00, 0x00]); // i32.load8_u
    out.extend([GC, ARRAY_SET]);
    write_reloc_index(out, relocs, RelocKind::TypeUnsigned, heap);
    index(out, GET, 2);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 2);
    out.extend([0x0c, 0, END, END]);
    index(out, GET, 3);
    out.extend([REF_AS_NON_NULL, END]);
}

fn emit_platform_dir_reply(
    out: &mut Vec<u8>,
    mut relocs: Option<&mut Vec<Reloc>>,
    str_heap: usize,
    buf_heap: usize,
) {
    // Param: 0=len(i64) -> (ref $buf_heap)
    // Locals: 1=n, 2=i, 3=count, 4=start, 5=slot, 6=j, 7=elen (7 i32s),
    //         8=buf(ref null $buf_heap), 9=str(ref null $str_heap)
    out.extend([3, 7, I32, 1, 0x63]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeSigned, buf_heap);
    out.extend([1, 0x63]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeSigned, str_heap);

    index(out, GET, 0);
    out.push(0xa7); // i32.wrap_i64
    index(out, 0x22, 1); // tee n
    out.extend([0x45, 0x04, EMPTY]); // if n == 0 -> return empty buffer
    int_const(out, I32, 0);
    out.extend([GC, ARRAY_NEW_DEFAULT]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, buf_heap);
    out.extend([0x0f, END]); // return; end

    // Pass 1: count = 1 + number of NUL separators in [0..n)
    int_const(out, I32, 1);
    index(out, SET, 3);
    int_const(out, I32, 0);
    index(out, SET, 2);
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 2);
    index(out, GET, 1);
    out.extend([0x4f, 0x0d, 1]); // i >= n -> break
    index(out, GET, 2);
    out.extend([0x2d, 0x00, 0x00, 0x45, 0x04, EMPTY]); // if load8_u(i) == 0
    index(out, GET, 3);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 3);
    out.push(END);
    index(out, GET, 2);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 2);
    out.extend([0x0c, 0, END, END]);

    // Allocate result buffer of length `count`
    index(out, GET, 3);
    out.extend([GC, ARRAY_NEW_DEFAULT]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, buf_heap);
    index(out, SET, 8);

    // Pass 2: split entries on NUL and at i == n
    int_const(out, I32, 0);
    index(out, SET, 4); // start = 0
    int_const(out, I32, 0);
    index(out, SET, 5); // slot = 0
    int_const(out, I32, 0);
    index(out, SET, 2); // i = 0
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 2);
    index(out, GET, 1);
    out.extend([0x4b, 0x0d, 1]); // i > n -> break
    // Short-circuit: is_sep = (i == n) ? 1 : (load8_u(i) == 0)
    index(out, GET, 2);
    index(out, GET, 1);
    out.extend([0x46, 0x04, I32]); // if i == n (result i32)
    int_const(out, I32, 1);
    out.push(0x05); // else
    index(out, GET, 2);
    out.extend([0x2d, 0x00, 0x00, 0x45, END]); // load8_u(i) == 0
    out.extend([0x04, EMPTY]); // if is_sep
    index(out, GET, 2);
    index(out, GET, 4);
    out.push(0x6b); // elen = i - start
    index(out, 0x22, 7);
    out.extend([GC, ARRAY_NEW_DEFAULT]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, str_heap);
    index(out, SET, 9);
    int_const(out, I32, 0);
    index(out, SET, 6); // j = 0
    out.extend([0x02, EMPTY, 0x03, EMPTY]);
    index(out, GET, 6);
    index(out, GET, 7);
    out.extend([0x4f, 0x0d, 1]); // j >= elen -> break
    index(out, GET, 9);
    index(out, GET, 6);
    index(out, GET, 4);
    index(out, GET, 6);
    out.extend([0x6a, 0x2d, 0x00, 0x00]); // load8_u(start + j)
    out.extend([GC, ARRAY_SET]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, str_heap);
    index(out, GET, 6);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 6);
    out.extend([0x0c, 0, END, END]);
    index(out, GET, 8);
    index(out, GET, 5);
    index(out, GET, 9);
    out.push(REF_AS_NON_NULL);
    out.extend([GC, ARRAY_SET]);
    write_reloc_index(out, relocs, RelocKind::TypeUnsigned, buf_heap);
    index(out, GET, 5);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 5); // slot += 1
    index(out, GET, 2);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 4); // start = i + 1
    out.push(END); // end if is_sep
    index(out, GET, 2);
    int_const(out, I32, 1);
    out.push(0x6a);
    index(out, SET, 2); // i += 1
    out.extend([0x0c, 0, END, END]);

    index(out, GET, 8);
    out.extend([REF_AS_NON_NULL, END]);
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
enum V4SimdKind {
    U64Add = 0,
    F64Add = 1,
    F64Mul = 2,
}

fn module_uses_gc_live_bytes(module: &SsaModule) -> bool {
    module.functions.iter().any(|f| {
        f.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| {
                matches!(inst.op, InstOp::Intrinsic { op: Intrinsic::GcLiveBytes, .. })
            })
        })
    })
}

fn emit_v4_simd_helper(
    out: &mut Vec<u8>,
    mut relocs: Option<&mut Vec<Reloc>>,
    heap: usize,
    kind: V4SimdKind,
) {
    // Params: 0 = a ((ref $arr)), 1 = b ((ref $arr)) -> (ref $arr)
    // Locals: 2 = out ((ref null $arr)), 3 = vres (v128)
    out.extend([2, 1, 0x63]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeSigned, heap);
    out.extend([1, V128]);
    let (splat, replace_lane, extract_lane, binop): (u32, u32, u32, u32) = match kind {
        V4SimdKind::U64Add => (18, 30, 29, 206), // i64x2.splat/replace_lane/extract_lane/add
        V4SimdKind::F64Add => (20, 34, 33, 240), // f64x2.splat/replace_lane/extract_lane/add
        V4SimdKind::F64Mul => (20, 34, 33, 242), // f64x2.splat/replace_lane/extract_lane/mul
    };
    int_const(out, I32, 4);
    out.extend([GC, ARRAY_NEW_DEFAULT]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, SET, 2);
    for base in [0i64, 2i64] {
        // Pack a[base..base+2] into v128
        index(out, GET, 0);
        int_const(out, I32, base);
        out.extend([GC, ARRAY_GET]);
        write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
        out.push(SIMD);
        uleb(out, splat as usize);
        index(out, GET, 0);
        int_const(out, I32, base + 1);
        out.extend([GC, ARRAY_GET]);
        write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
        out.push(SIMD);
        uleb(out, replace_lane as usize);
        out.push(1);
        // Pack b[base..base+2] into v128
        index(out, GET, 1);
        int_const(out, I32, base);
        out.extend([GC, ARRAY_GET]);
        write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
        out.push(SIMD);
        uleb(out, splat as usize);
        index(out, GET, 1);
        int_const(out, I32, base + 1);
        out.extend([GC, ARRAY_GET]);
        write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
        out.push(SIMD);
        uleb(out, replace_lane as usize);
        out.push(1);
        // Hardware v128 binop
        out.push(SIMD);
        uleb(out, binop as usize);
        index(out, SET, 3);
        // Unpack lane 0 and lane 1 into out[base..base+2]
        for lane in 0u8..2u8 {
            index(out, GET, 2);
            int_const(out, I32, base + i64::from(lane));
            index(out, GET, 3);
            out.push(SIMD);
            uleb(out, extract_lane as usize);
            out.push(lane);
            out.extend([GC, ARRAY_SET]);
            write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
        }
    }
    index(out, GET, 2);
    out.extend([REF_AS_NON_NULL, END]);
}

fn emit_callable_wrapper(out: &mut Vec<u8>, direct: usize, params: usize) {
    out.push(0); // no locals
    for i in 1..params { index(out, GET, i); } // ignore environment parameter 0
    index(out, RETURN_CALL, direct);
    out.push(END);
}

// Wasm has no bottom result tuple matching arbitrary numeric/reference
// results. A typed caller discards its frame with return_call to this bridge.
// Only the bridge waits for the canonical void Never entry; all subsequent
// Never tail transfers are void and cannot add a second bridge frame.
fn emit_never_bridge(out: &mut Vec<u8>, target: usize, params: usize) {
    out.push(0);
    for i in 0..=params { index(out, GET, i); } // environment, source args, code reference
    index(out, CALL_REF, target);
    out.extend([UNREACHABLE, END]);
}

fn int_const(out: &mut Vec<u8>, kind: u8, bits: i64) {
    if kind == I32 {
        out.push(0x41);
        sleb(out, i64::from(bits as i32));
    } else {
        out.push(0x42);
        sleb(out, bits);
    }
}

fn write_global(out: &mut Vec<u8>, kind: WasmType) {
    kind.encode(out, true);
    out.push(1); // initialized by the module start function
    match kind {
        WasmType::Scalar(kind @ (I32 | I64)) => int_const(out, kind, 0),
        WasmType::Scalar(F32) => out.extend([0x43, 0, 0, 0, 0]),
        WasmType::Scalar(F64) => out.extend([0x44, 0, 0, 0, 0, 0, 0, 0, 0]),
        WasmType::Ref(id) | WasmType::NullableRef(id) => {
            out.push(0xd0); // ref.null
            sleb(out, id as i64);
        }
        _ => unreachable!(),
    }
    out.push(END);
}

// Private identities are dense words, assigned after reachability at link time.
// Keep the low 16 bits free for the exact effects of a boxed function.
fn write_dynamic_type(out: &mut Vec<u8>, number: usize) {
    out.extend([I64, 0]); // immutable global
    int_const(out, I64, (number as i64) << 16);
    out.push(END);
}

fn write_exception_tag(out: &mut Vec<u8>, signature: Option<usize>) {
    if let Some(signature) = signature {
        index(out, 13, 2 + uleb_size(signature));
        out.extend([1, 0]); // one exception tag, attribute 0
        uleb(out, signature);
    }
}

// Passive data segments keep literal payload linear in the UTF-8 size,
// rather than encoding one instruction per byte. Startup constructs each
// live literal once, before running ordinary global initializers.
// https://webassembly.github.io/spec/core/binary/instructions.html#aggregate-instructions
#[derive(Default)]
struct LiteralData {
    by_bytes: HashMap<Vec<u8>, usize>,
    segments: Vec<u8>,
}

impl LiteralData {
    fn add_segment(&mut self, payload: &[u8]) -> usize {
        if let Some(&seg) = self.by_bytes.get(payload) {
            return seg;
        }
        let count = self.by_bytes.len();
        self.segments.push(1); // passive segment
        bytes(&mut self.segments, payload);
        self.by_bytes.insert(payload.to_vec(), count);
        count
    }

    fn initialize(&mut self, body: &mut Vec<u8>, heap: usize, text: &str, global: usize) {
        let segment = self.add_segment(text.as_bytes());
        int_const(body, I32, 0);
        int_const(body, I32, text.len() as i64);
        body.push(GC);
        index(body, ARRAY_NEW_DATA, heap);
        uleb(body, segment);
        index(body, 0x24, global);
    }

    fn initialize_bigint(
        &mut self,
        body: &mut Vec<u8>,
        bigint_heap: usize,
        limbs_heap: usize,
        sign: i32,
        limbs: &[u32],
        global: usize,
    ) {
        int_const(body, I32, i64::from(sign));
        if limbs.is_empty() {
            int_const(body, I32, 0);
            body.push(GC);
            index(body, ARRAY_NEW_DEFAULT, limbs_heap);
        } else {
            let mut raw = Vec::with_capacity(limbs.len() * 4);
            for &limb in limbs {
                raw.extend_from_slice(&limb.to_le_bytes());
            }
            let segment = self.add_segment(&raw);
            int_const(body, I32, 0);
            int_const(body, I32, limbs.len() as i64);
            body.push(GC);
            index(body, ARRAY_NEW_DATA, limbs_heap);
            uleb(body, segment);
        }
        body.push(GC);
        index(body, STRUCT_NEW, bigint_heap);
        index(body, 0x24, global);
    }

    fn write_count(&self, out: &mut Vec<u8>) {
        let count = self.by_bytes.len();
        if count != 0 {
            index(out, 12, uleb_size(count)); // DataCount comes before Code
            uleb(out, count);
        }
    }

    fn write_section(&self, out: &mut Vec<u8>) {
        vector_section(out, 11, self.by_bytes.len(), &self.segments);
    }
}

fn bigint_to_u32_limbs(b: &flisp_common::BigInt) -> (i32, Vec<u32>) {
    let mut limbs = Vec::with_capacity(b.limbs().len() * 2);
    for &w in b.limbs() {
        limbs.push(w as u32);
        limbs.push((w >> 32) as u32);
    }
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
    let sign = if b.is_negative() && !limbs.is_empty() { 1 } else { 0 };
    (sign, limbs)
}

#[derive(Default)]
struct Globals<'a> {
    by_id: HashMap<BindingId, Global>,
    literals: HashMap<&'a str, usize>,
    literal_order: Vec<(usize, &'a str, usize)>,
    bigint_literals: HashMap<(i32, Vec<u32>), usize>,
    bigint_literal_order: Vec<(usize, usize, i32, Vec<u32>, usize)>,
    dynamic_types: HashMap<Fingerprint, usize>,
    exception_signature: Option<usize>,
    gc_live_bytes: Option<usize>,
    declarations: Vec<u8>,
    count: usize,
    object: Option<ObjectGlobals<'a>>,
}

struct ObjectGlobals<'a> {
    owns: &'a dyn Fn(BindingId) -> bool,
    entries: Vec<GlobalEntry>,
}

struct Global {
    ty: Type,
    index: Option<usize>,
    written: bool,
}

impl<'a> Globals<'a> {
    fn init_gc_live_bytes(&mut self) -> usize {
        *self.gc_live_bytes.get_or_insert_with(|| {
            let index = self.count;
            self.count += 1;
            if let Some(object) = &mut self.object {
                object.entries.push(GlobalEntry::GcLiveBytes);
            } else {
                write_global(&mut self.declarations, WasmType::Scalar(I64));
            }
            index
        })
    }

    fn literal(&mut self, text: &'a str, types: &mut Types) -> Result<usize> {
        u32::try_from(text.len()).map_err(|_| "String literal exceeds the Wasm GC u32 length limit")?;
        Ok(*self.literals.entry(text).or_insert_with(|| {
            let index = self.count;
            self.count += 1;
            let heap = types.string_heap();
            let ty = WasmType::Ref(heap);
            if let Some(object) = &mut self.object {
                object.entries.push(GlobalEntry::Literal { ty, text: text.to_owned() });
            } else {
                write_global(&mut self.declarations, ty);
                self.literal_order.push((heap, text, index));
            }
            index
        }))
    }

    fn bigint_literal(&mut self, value: &flisp_common::BigInt, types: &mut Types) -> Result<usize> {
        let (sign, limbs) = bigint_to_u32_limbs(value);
        u32::try_from(limbs.len()).map_err(|_| "BigInt literal exceeds Wasm GC array limit")?;
        Ok(*self.bigint_literals.entry((sign, limbs.clone())).or_insert_with(|| {
            let index = self.count;
            self.count += 1;
            let limbs_heap = types.bigint_limbs_heap();
            let bigint_heap = types.bigint_heap();
            let ty = WasmType::Ref(bigint_heap);
            if let Some(object) = &mut self.object {
                object.entries.push(GlobalEntry::BigIntLiteral { ty, sign, limbs });
            } else {
                write_global(&mut self.declarations, ty);
                self.bigint_literal_order.push((bigint_heap, limbs_heap, sign, limbs, index));
            }
            index
        }))
    }

    fn dynamic_type(&mut self, contract: Fingerprint) -> usize {
        *self.dynamic_types.entry(contract).or_insert_with(|| {
            let index = self.count;
            self.count += 1;
            if let Some(object) = &mut self.object {
                object.entries.push(GlobalEntry::DynamicType(contract));
            } else {
                write_dynamic_type(&mut self.declarations, index + 1);
            }
            index
        })
    }

    fn access(&mut self, binding: BindingId, ty: &Type, write: bool, types: &mut Types) -> Result<Option<usize>> {
        let global = match self.by_id.entry(binding) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let index = types.repr(ty)?.map(|kind| {
                    let index = self.count;
                    self.count += 1;
                    if let Some(object) = &mut self.object {
                        let entry = if (object.owns)(binding) {
                            GlobalEntry::Defined { ty: kind, binding }
                        } else {
                            GlobalEntry::Imported { ty: kind, binding }
                        };
                        object.entries.push(entry);
                    } else {
                        write_global(&mut self.declarations, kind);
                    }
                    index
                });
                e.insert(Global { ty: ty.clone(), index, written: false })
            }
        };
        if !compatible(&global.ty, ty, types.definitions()) {
            return Err(format!("global #{} used with conflicting types {:?} and {ty:?}", binding.0, global.ty));
        }
        global.written |= write;
        Ok(global.index)
    }

    fn finish(self, out: &mut Vec<u8>) -> Result<()> {
        if let Some(binding) = self.by_id.iter().filter(|(_, g)| !g.written).map(|(id, _)| id.0).min() {
            return Err(format!("LoadGlobal references undefined global #{binding}"));
        }
        vector_section(out, 6, self.count, &self.declarations);
        Ok(())
    }
}

struct Functions<'a> {
    by_id: HashMap<FuncId, &'a SsaFunction>,
    indices: HashMap<(FuncId, Option<WasmType>, bool), usize>,
    flat_captures: HashMap<FuncId, Vec<(&'a Type, Option<usize>)>>,
    pending: Vec<Pending<'a>>,
    wrappers: HashMap<FuncId, (usize, usize)>,
    bridges: HashMap<(usize, WasmType), usize>,
    decimal: Option<usize>,
    numeric_errors: [Option<usize>; 2],
    platform_exchange: Option<usize>,
    platform_reply: Option<usize>,
    platform_dir_reply: Option<usize>,
    v4_simd: [Option<usize>; 3],
    two_way_search: Option<usize>,
    bigint: Option<BigIntRuntime>,
    closures: HashMap<FuncId, ClosureLayout<'a>>,
    references: BTreeSet<usize>,
    owns: Option<&'a dyn Fn(BindingId) -> bool>,
    initializer: Option<FuncId>,
}

#[derive(Clone, Copy)]
enum Pending<'a> {
    Body { func: &'a SsaFunction, never_result: Option<WasmType>, imported: bool, flat: bool },
    Wrapper { direct: usize, signature: usize, params: usize },
    NeverBridge { signature: usize, target: usize, params: usize },
    Decimal { signature: usize, heap: usize },
    NumericError { signature: usize, heap: usize, error: NumericError, prefix: usize, trailing: usize },
    PlatformImport,
    PlatformExchange { signature: usize, heap: usize },
    PlatformReply { signature: usize, heap: usize },
    PlatformDirReply { signature: usize, str_heap: usize, buf_heap: usize },
    V4Simd { signature: usize, heap: usize, kind: V4SimdKind },
    TwoWaySearch { signature: usize, heap: usize },
    BigInt { signature: usize, helper: BigIntHelper, rt: BigIntRuntime },
}

struct ClosureLayout<'a> {
    heap: usize,
    slots: Vec<Option<(usize, Field, &'a Type)>>,
}

impl<'a> Functions<'a> {
    fn new(module: &'a SsaModule, owns: Option<&'a dyn Fn(BindingId) -> bool>) -> Result<Self> {
        let by_id: HashMap<_, _> = module.functions.iter().map(|f| (f.id, f)).collect();
        if by_id.len() != module.functions.len() {
            return Err("duplicate function IDs".into());
        }
        Ok(Self {
            by_id, indices: HashMap::new(), pending: Vec::new(), owns, initializer: module.init_func,
            flat_captures: HashMap::new(),
            wrappers: HashMap::new(), bridges: HashMap::new(), closures: HashMap::new(), references: BTreeSet::new(),
            decimal: None,
            numeric_errors: [None; 2],
            platform_exchange: None,
            platform_reply: None,
            platform_dir_reply: None,
            v4_simd: [None; 3],
            two_way_search: None,
            bigint: None,
        })
    }

    fn is_imported(&self, func: &SsaFunction) -> bool {
        self.owns.is_some_and(|owns| !func.is_closure_fn && Some(func.id) != self.initializer && !owns(func.binding_id))
    }

    fn target(&self, id: FuncId) -> Result<&'a SsaFunction> {
        self.by_id.get(&id).copied().ok_or_else(|| format!("unresolved function #{}", id.0))
    }

    fn body_signature(
        &self, func: &SsaFunction, flat: bool, types: &mut Types,
    ) -> Result<(Vec<WasmType>, Option<WasmType>)> {
        let (mut params, result) = types.signature(func, func.is_closure_fn && !flat)?;
        if flat {
            let captures = &self.flat_captures[&func.id];
            params.reserve(captures.len());
            for &(ty, _) in captures { params.extend(types.repr(ty)?); }
        }
        Ok((params, result))
    }

    fn intern(&mut self, id: FuncId, tail_result: Option<WasmType>) -> Result<(usize, &'a SsaFunction)> {
        let func = self.target(id)?;
        Ok((self.intern_body(func, tail_result, false), func))
    }

    fn intern_body(&mut self, func: &'a SsaFunction, tail_result: Option<WasmType>, flat: bool) -> usize {
        // A Never function can be used at any result type. Give its body the
        // caller's Wasm result type so a true return_call still validates.
        let never_result = (func.ret_ty == Type::Never).then_some(tail_result).flatten();
        let imported = self.is_imported(func);
        debug_assert!(!imported || never_result.is_none(), "object tails are specialized at link time");
        *self.indices.entry((func.id, never_result, flat)).or_insert_with(|| {
            let i = self.pending.len();
            self.pending.push(Pending::Body { func, never_result, imported, flat });
            i
        })
    }


    fn never_bridge(
        &mut self, target: usize, result: WasmType, shape: &CallShape, types: &mut Types,
    ) -> Result<usize> {
        if let Some(&bridge) = self.bridges.get(&(target, result)) { return Ok(bridge); }
        let (mut params, _) = types.callable_signature(shape)?;
        let argc = params.len();
        params.push(WasmType::Ref(target));
        let signature = types.intern(Composite::Function { params, result: Some(result) });
        let i = self.pending.len();
        self.pending.push(Pending::NeverBridge { signature, target, params: argc });
        self.bridges.insert((target, result), i);
        Ok(i)
    }

    fn two_way_search(&mut self, types: &mut Types) -> usize {
        if let Some(index) = self.two_way_search {
            return index;
        }
        let heap = types.string_heap();
        let str_ref = WasmType::Ref(heap);
        let signature = types.intern(Composite::Function {
            params: vec![str_ref, str_ref],
            result: Some(WasmType::Scalar(I64)),
        });
        let index = self.pending.len();
        self.pending.push(Pending::TwoWaySearch { signature, heap });
        self.two_way_search = Some(index);
        index
    }

    fn v4_simd(&mut self, kind: V4SimdKind, elem: &Type, types: &mut Types) -> Result<usize> {
        let slot = &mut self.v4_simd[kind as usize];
        if let Some(index) = *slot {
            return Ok(index);
        }
        let WasmType::Ref(heap) = types.array_repr(elem)? else { unreachable!() };
        let arr_ref = WasmType::Ref(heap);
        let signature = types.intern(Composite::Function {
            params: vec![arr_ref, arr_ref],
            result: Some(arr_ref),
        });
        let index = self.pending.len();
        self.pending.push(Pending::V4Simd { signature, heap, kind });
        *slot = Some(index);
        Ok(index)
    }

    fn decimal(&mut self, types: &mut Types) -> usize {
        *self.decimal.get_or_insert_with(|| {
            let heap = types.string_heap();
            let signature = types.intern(Composite::Function {
                params: vec![WasmType::Scalar(I64), WasmType::Scalar(I32)],
                result: Some(WasmType::Ref(heap)),
            });
            let index = self.pending.len();
            self.pending.push(Pending::Decimal { signature, heap });
            index
        })
    }

    fn numeric_error(&mut self, error: NumericError, types: &mut Types, globals: &mut Globals<'a>) -> Result<usize> {
        let slot = &mut self.numeric_errors[error as usize];
        if let Some(index) = *slot {
            return Ok(index);
        }
        let heap = types.string_heap();
        let (left, right, argc) = error.components();
        let prefix = globals.literal(left, types)?;
        let trailing = globals.literal(right, types)?;
        let signature = types.intern(Composite::Function {
            params: vec![WasmType::Scalar(I64); usize::from(argc)],
            result: Some(WasmType::Ref(heap)),
        });
        let index = self.pending.len();
        self.pending.push(Pending::NumericError { signature, heap, error, prefix, trailing });
        *slot = Some(index);
        Ok(index)
    }

    fn platform_exchange(&mut self, types: &mut Types) -> usize {
        *self.platform_exchange.get_or_insert_with(|| {
            let heap = types.string_heap();
            let signature = types.intern(Composite::Function {
                params: vec![
                    WasmType::Scalar(I32),
                    WasmType::Scalar(I64),
                    WasmType::Ref(heap),
                    WasmType::Ref(heap),
                ],
                result: Some(WasmType::Scalar(I64)),
            });
            let index = self.pending.len();
            self.pending.push(Pending::PlatformExchange { signature, heap });
            index
        })
    }

    fn platform_reply(&mut self, types: &mut Types) -> usize {
        *self.platform_reply.get_or_insert_with(|| {
            let heap = types.string_heap();
            let signature = types.intern(Composite::Function {
                params: vec![WasmType::Scalar(I64)],
                result: Some(WasmType::Ref(heap)),
            });
            let index = self.pending.len();
            self.pending.push(Pending::PlatformReply { signature, heap });
            index
        })
    }

    fn platform_dir_reply(&mut self, types: &mut Types) -> Result<usize> {
        if let Some(index) = self.platform_dir_reply {
            return Ok(index);
        }
        let str_heap = types.string_heap();
        let WasmType::Ref(buf_heap) = types.array_repr(&Type::String)? else { unreachable!() };
        let signature = types.intern(Composite::Function {
            params: vec![WasmType::Scalar(I64)],
            result: Some(WasmType::Ref(buf_heap)),
        });
        let index = self.pending.len();
        self.pending.push(Pending::PlatformDirReply { signature, str_heap, buf_heap });
        self.platform_dir_reply = Some(index);
        Ok(index)
    }

    fn bigint(&mut self, types: &mut Types, globals: &mut Globals<'a>) -> Result<BigIntRuntime> {
        if let Some(rt) = self.bigint {
            return Ok(rt);
        }
        let str_heap = types.string_heap();
        let limbs_heap = types.bigint_limbs_heap();
        let bigint_heap = types.bigint_heap();
        let any_box_heap = types.intern(Composite::AnyBox);
        let exc_sig = types.intern(Composite::Function {
            params: vec![WasmType::Ref(any_box_heap)],
            result: None,
        });
        if globals.object.is_none() {
            globals.exception_signature = Some(exc_sig);
        }
        let (str_contract, _) = types.dynamic_contract(&Type::String);
        let str_type_global = globals.dynamic_type(str_contract);
        let str_name_global = globals.literal("String", types)?;
        let div_zero_msg = globals.literal("ArithmeticError: BigInt division by zero", types)?;
        let rem_zero_msg = globals.literal("ArithmeticError: BigInt remainder by zero", types)?;
        let range_msg = globals.literal("ArithmeticError: BigInt out of I64 range", types)?;

        let r_bi = WasmType::Ref(bigint_heap);
        let r_limbs = WasmType::Ref(limbs_heap);
        let r_str = WasmType::Ref(str_heap);
        let s_i32 = WasmType::Scalar(I32);
        let s_i64 = WasmType::Scalar(I64);

        let base = self.pending.len();
        let rt = BigIntRuntime {
            bigint_heap,
            limbs_heap,
            str_heap,
            norm: base,
            from_i64: base + 1,
            to_i64: base + 2,
            neg: base + 3,
            cmp_abs: base + 4,
            cmp: base + 5,
            add_abs: base + 6,
            sub_abs: base + 7,
            add: base + 8,
            sub: base + 9,
            slice_limbs: base + 10,
            shift_add: base + 11,
            mul_abs: base + 12,
            mul: base + 13,
            div_rem: base + 14,
            pow: base + 15,
            to_string: base + 16,
            hash: base + 17,
            any_box_heap,
            exc_sig,
            str_type_global,
            str_name_global,
            div_zero_msg,
            rem_zero_msg,
            range_msg,
        };
        let specs: [(BigIntHelper, Vec<WasmType>, Option<WasmType>); 18] = [
            (BigIntHelper::Norm, vec![r_limbs, s_i32], Some(r_bi)),
            (BigIntHelper::FromI64, vec![s_i64], Some(r_bi)),
            (BigIntHelper::ToI64, vec![r_bi], Some(s_i64)),
            (BigIntHelper::Neg, vec![r_bi], Some(r_bi)),
            (BigIntHelper::CmpAbs, vec![r_limbs, r_limbs], Some(s_i32)),
            (BigIntHelper::Cmp, vec![r_bi, r_bi], Some(s_i32)),
            (BigIntHelper::AddAbs, vec![r_limbs, r_limbs], Some(r_limbs)),
            (BigIntHelper::SubAbs, vec![r_limbs, r_limbs], Some(r_limbs)),
            (BigIntHelper::Add, vec![r_bi, r_bi], Some(r_bi)),
            (BigIntHelper::Sub, vec![r_bi, r_bi], Some(r_bi)),
            (BigIntHelper::SliceLimbs, vec![r_limbs, s_i32, s_i32], Some(r_limbs)),
            (BigIntHelper::ShiftAdd, vec![r_limbs, r_limbs, s_i32], None),
            (BigIntHelper::MulAbs, vec![r_limbs, r_limbs], Some(r_limbs)),
            (BigIntHelper::Mul, vec![r_bi, r_bi], Some(r_bi)),
            (BigIntHelper::DivRem, vec![r_bi, r_bi, s_i32], Some(r_bi)),
            (BigIntHelper::Pow, vec![r_bi, s_i64], Some(r_bi)),
            (BigIntHelper::ToString, vec![r_bi], Some(r_str)),
            (BigIntHelper::Hash, vec![r_bi], Some(s_i64)),
        ];
        for (helper, params, result) in specs {
            let signature = types.intern(Composite::Function { params, result });
            self.pending.push(Pending::BigInt { signature, helper, rt });
        }
        self.bigint = Some(rt);
        Ok(rt)
    }
}

#[derive(Clone, Copy)]
struct ArrayAddress<'a> {
    sequence: &'a Type,
    stride: u32,
    // Wasm keeps a reference to the original sequence, never an interior pointer.
    source: ValueId,
}

#[derive(Clone, Copy)]
struct Value<'a> {
    ty: &'a Type,
    local: Option<usize>,
    null: bool,
    nullable_param: bool,
    array_ptr: Option<ArrayAddress<'a>>,
}

impl Value<'_> {
    fn push_local(self, out: &mut Vec<u8>, param_count: usize) -> bool {
        let Some(local) = self.local else { return false };
        index(out, GET, local);
        if (local >= param_count || self.nullable_param)
            && (sequence_type(self.ty) || matches!(self.ty, Type::Any | Type::String | Type::BigInt | Type::Cell(_) | Type::Named { .. } | Type::Fn { .. }))
        {
            out.push(REF_AS_NON_NULL);
        }
        true
    }
}

struct FunctionEmitter<'a, 'b> {
    out: &'b mut Vec<u8>,
    relocations: Option<&'b mut Vec<Reloc>>,
    func: &'a SsaFunction,
    wasm_result: Option<WasmType>,
    funcs: &'b mut Functions<'a>,
    globals: &'b mut Globals<'a>,
    types: &'b mut Types<'a>,
    values: HashMap<ValueId, Value<'a>>,
    labels: Vec<Option<usize>>,
    depth: usize,
    param_count: usize,
    environment: Option<usize>,
    text_index: Option<usize>,
    str_tmp: Option<usize>,
    caught: Option<usize>,
    platform_status: Option<usize>,
    flat: bool,
    call_sites: HashMap<ValueId, &'a SsaInst>,
    locations: Option<&'b mut CodeLocations>,
    locals: usize,
}

impl<'a, 'b> FunctionEmitter<'a, 'b> {
    fn new(
        out: &'b mut Vec<u8>,
        func: &'a SsaFunction,
        funcs: &'b mut Functions<'a>,
        globals: &'b mut Globals<'a>,
        types: &'b mut Types<'a>,
        wasm_result: Option<WasmType>,
        flat: bool,
        locations: Option<&'b mut CodeLocations>,
    ) -> Self {
        Self {
            out, func, wasm_result, funcs, globals, types, values: HashMap::new(),
            labels: vec![None; func.blocks.len()], depth: 0, param_count: 0, locals: 0, locations,
            environment: None, flat, call_sites: HashMap::new(), text_index: None, str_tmp: None,
            caught: None,
            platform_status: None,
            relocations: None,
        }
    }

    fn reloc_index(&mut self, kind: RelocKind, index: usize) {
        if kind == RelocKind::FuncRef && self.relocations.is_none() {
            self.funcs.references.insert(index);
        }
        write_reloc_index(self.out, self.relocations.as_deref_mut(), kind, index);
    }

    fn gc_index(&mut self, opcode: u8, ty: usize) {
        self.out.extend([GC, opcode]);
        self.reloc_index(RelocKind::TypeUnsigned, ty);
    }

    fn value_type(&mut self, ty: WasmType, nullable: bool) {
        match ty {
            WasmType::Scalar(_) | WasmType::Struct => ty.encode(self.out, nullable),
            WasmType::Ref(id) => {
                self.out.push(if nullable { 0x63 } else { 0x64 });
                self.reloc_index(RelocKind::TypeSigned, id);
            }
            WasmType::NullableRef(id) => {
                self.out.push(0x63);
                self.reloc_index(RelocKind::TypeSigned, id);
            }
        }
    }

    fn emit(mut self, exposed: bool) -> Result<()> {
        if self.func.blocks.is_empty() || !self.func.blocks[0].params.is_empty() {
            return Err("invalid CFG entry block".into());
        }
        if self.try_emit_simd_idiom()? {
            return Ok(());
        }
        let dom = DomTree::compute(self.func);
        let mut positions = vec![usize::MAX; self.func.blocks.len()];
        let mut headers = vec![false; positions.len()];
        for (i, block) in dom.rpo.iter().enumerate() {
            positions[block.0 as usize] = i;
        }
        for &block in &dom.rpo {
            for succ in self.func.block(block).term.successors() {
                let Some(&pos) = positions.get(succ.0 as usize) else {
                    return Err(format!("bb{} targets nonexistent bb{}", block.0, succ.0));
                };
                if pos <= positions[block.0 as usize] {
                    if !dom.dominates(succ, block) {
                        return Err(format!("irreducible CFG: backedge bb{} -> bb{} enters a loop without a unique header", block.0, succ.0));
                    }
                    headers[succ.0 as usize] = true;
                }
            }
        }

        self.declare_locals(&dom)?;
        if let Some(locations) = &mut self.locations {
            locations.begin_function(&self.func.name, &self.func.param_names, self.out.len());
            for (idx, &(_pv, ref pty)) in self.func.params.iter().enumerate() {
                let pname = self.func.param_names.get(idx).map(String::as_str).unwrap_or("");
                if !pname.is_empty() {
                    locations.add_typed_param(pname, DebugType::from_ir(pty), DebugLoc::None);
                }
            }
            let param_set: HashSet<ValueId> = self.func.params.iter().map(|(v, _)| *v).collect();
            for bb in &self.func.blocks {
                for inst in &bb.insts {
                    if param_set.contains(&inst.result) || matches!(inst.ty, Type::Unit | Type::Never) {
                        continue;
                    }
                    locations.add_local(
                        &format!("v{}", inst.result.0),
                        DebugType::from_ir(&inst.ty),
                        DebugLoc::None,
                    );
                }
            }
        }
        if let Some(local) = self.environment {
            index(self.out, GET, 0);
            self.cast_ref(self.funcs.closures[&self.func.id].heap);
            index(self.out, SET, local);
        }
        if exposed {
            for &(v, ref ty) in &self.func.params {
                let local = self.value(v)?.local;
                match *ty {
                    Type::Bool => {
                        let local = local.unwrap();
                        index(self.out, GET, local);
                        self.out.extend([0x45, 0x45]); // canonicalize a host boolean
                        index(self.out, SET, local);
                    }
                    Type::Char => {
                        self.invalid_char(v)?;
                        self.trap_if(); // externally supplied value violates its representation contract
                    }
                    Type::Int(w) if w.bits() < 32 => {
                        let local = local.unwrap();
                        index(self.out, GET, local);
                        self.normalize(w);
                        index(self.out, SET, local);
                    }
                    Type::Array { len, .. } => {
                        // A host might pass an array with the same Wasm
                        // storage type but a different fixed Flisp length.
                        let val = self.value(v)?;
                        if val.nullable_param {
                            let local = local.unwrap();
                            index(self.out, GET, local);
                            self.out.extend([0xd1, 0x45, 0x04, EMPTY]); // ref.is_null; i32.eqz; if
                            self.get(v)?;
                            self.out.extend([GC, ARRAY_LEN]);
                            int_const(self.out, I32, len as i64);
                            self.out.push(0x47); // i32.ne
                            self.trap_if();
                            self.out.push(END);
                        } else {
                            self.get(v)?;
                            self.out.extend([GC, ARRAY_LEN]);
                            int_const(self.out, I32, len as i64);
                            self.out.push(0x47); // i32.ne
                            self.trap_if();
                        }
                    }
                    _ => {}
                }
            }
        }
        let ends_with_loop = self.emit_tree(&dom, &headers)?;
        if ends_with_loop && self.wasm_result.is_some() {
            // Wasm validation does not propagate stack polymorphism out of a loop.
            self.out.push(UNREACHABLE);
        }
        self.out.push(END);
        if let Some(locations) = &mut self.locations {
            locations.end_function(self.out.len());
        }
        Ok(())
    }

    /// Lower recognized vectorizable slice idioms (`U64SumReduction`, `ByteSumReduction`,
    /// `ByteCountScan`, `ByteFindScan`, `U64AffineTransform`) directly to WebAssembly
    /// Fixed-Width `v128` SIMD (`0xFD` prefix) on WasmGC slice arrays.
    fn try_emit_simd_idiom(&mut self) -> Result<bool> {
        if self.func.is_closure_fn
            || self.func.vector_idioms.len() != 1
            || self.func.vectorizable_loops.len() != 1
        {
            return Ok(false);
        }
        let is_affine = matches!(
            self.func.vector_idioms[0],
            LoopVectorIdiom::U64AffineTransform { .. }
        );
        if is_affine {
            if self.wasm_result.is_some() {
                return Ok(false);
            }
        } else if self.wasm_result != Some(WasmType::Scalar(I64)) {
            return Ok(false);
        }
        let Some((first_param, first_ty)) = self.func.params.first() else {
            return Ok(false);
        };
        let Some(elem) = slice_element_type(first_ty) else {
            return Ok(false);
        };
        let mut consts = HashMap::<ValueId, i64>::new();
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                if let InstOp::Const(c) = &inst.op {
                    match c {
                        SsaConst::Int(v, _) => { consts.insert(inst.result, *v); }
                        SsaConst::UInt(v, _) => { consts.insert(inst.result, *v as i64); }
                        _ => {}
                    }
                }
            }
        }
        let simd_op = |out: &mut Vec<u8>, op: u32| {
            out.push(SIMD);
            uleb(out, op as usize);
        };

        match &self.func.vector_idioms[0] {
            LoopVectorIdiom::U64SumReduction {
                slice_param,
                init_acc,
                scale,
                bias,
                clamp_negative,
                ..
            } if self.func.params.len() == 1
                && first_param == slice_param
                && matches!(elem, Type::Int(w) if w.bits() == 64) =>
            {
                let Some(&init_val) = consts.get(init_acc) else {
                    return Ok(false);
                };
                let view = self.types.view_repr(elem)?;
                let WasmType::Ref(arr_heap) = self.types.array_repr(elem)? else {
                    return Ok(false);
                };
                // Locals: param 0 = slice view;
                // local 1 = arr (ref null $arr); local 2 = i (i32); local 3 = end (i32);
                // local 4 = acc (i64); local 5 = tmp (i64);
                // local 6 = vacc (v128); local 7 = vtmp (v128); local 8 = vscale (v128); local 9 = vbias (v128)
                uleb(self.out, 4);
                uleb(self.out, 1);
                self.value_type(WasmType::Ref(arr_heap), true);
                uleb(self.out, 2);
                self.out.push(I32);
                uleb(self.out, 2);
                self.out.push(I64);
                uleb(self.out, 4);
                self.out.push(V128);

                if let Some(locations) = &mut self.locations {
                    locations.begin_function(&self.func.name, &self.func.param_names, self.out.len());
                }
                // arr = view.owner; i = view.start; end = i + view.length
                self.view_field(0, view, VIEW_OWNER);
                index(self.out, SET, 1);
                self.view_field(0, view, VIEW_START);
                index(self.out, SET, 2);
                index(self.out, GET, 2);
                self.view_field(0, view, VIEW_LENGTH);
                self.out.push(0x6a); // i32.add
                index(self.out, SET, 3);

                // vacc = v128.const [init_val, 0]
                simd_op(self.out, 12); // v128.const
                self.out.extend_from_slice(&init_val.to_le_bytes());
                self.out.extend_from_slice(&0u64.to_le_bytes());
                index(self.out, SET, 6);
                if *scale != 1 {
                    int_const(self.out, I64, *scale as i64);
                    simd_op(self.out, 18); // i64x2.splat
                    index(self.out, SET, 8);
                }
                if *bias != 0 {
                    int_const(self.out, I64, *bias as i64);
                    simd_op(self.out, 18); // i64x2.splat
                    index(self.out, SET, 9);
                }

                // 2x i64x2 SIMD loop while (end - i) >= 2
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]); // block; loop
                index(self.out, GET, 3);
                index(self.out, GET, 2);
                self.out.push(0x6b); // i32.sub
                int_const(self.out, I32, 2);
                self.out.extend([0x49, 0x0d, 1]); // i32.lt_u; br_if 1 (break)
                // Pack arr[i] and arr[i+1] into v128
                simd_op(self.out, 12);
                self.out.extend_from_slice(&[0u8; 16]);
                index(self.out, GET, 1);
                index(self.out, GET, 2);
                self.gc_index(ARRAY_GET, arr_heap);
                simd_op(self.out, 30); // i64x2.replace_lane 0
                self.out.push(0);
                index(self.out, GET, 1);
                index(self.out, GET, 2);
                int_const(self.out, I32, 1);
                self.out.push(0x6a);
                self.gc_index(ARRAY_GET, arr_heap);
                simd_op(self.out, 30); // i64x2.replace_lane 1
                self.out.push(1);
                if *scale != 1 {
                    index(self.out, GET, 8);
                    simd_op(self.out, 213); // i64x2.mul
                }
                if *bias != 0 {
                    index(self.out, GET, 9);
                    simd_op(self.out, 206); // i64x2.add
                }
                if *clamp_negative {
                    index(self.out, 0x22, 7); // local.tee 7 (vtmp)
                    simd_op(self.out, 12);
                    self.out.extend_from_slice(&[0u8; 16]); // vzero
                    index(self.out, GET, 7);
                    simd_op(self.out, 12);
                    self.out.extend_from_slice(&[0u8; 16]);
                    simd_op(self.out, 217); // i64x2.gt_s (vtmp > 0)
                    simd_op(self.out, 82); // v128.bitselect
                }
                index(self.out, GET, 6);
                simd_op(self.out, 206); // i64x2.add
                index(self.out, SET, 6);
                index(self.out, GET, 2);
                int_const(self.out, I32, 2);
                self.out.push(0x6a);
                index(self.out, SET, 2);
                self.out.extend([0x0c, 0, END, END]); // br 0; end loop; end block

                // Horizontal lane sum
                index(self.out, GET, 6);
                simd_op(self.out, 29); // i64x2.extract_lane 0
                self.out.push(0);
                index(self.out, GET, 6);
                simd_op(self.out, 29); // i64x2.extract_lane 1
                self.out.push(1);
                self.out.push(0x7c); // i64.add
                index(self.out, SET, 4);

                // Scalar tail (at most 1 element)
                index(self.out, GET, 2);
                index(self.out, GET, 3);
                self.out.extend([0x49, 0x04, EMPTY]); // i32.lt_u; if
                index(self.out, GET, 1);
                index(self.out, GET, 2);
                self.gc_index(ARRAY_GET, arr_heap);
                if *scale != 1 {
                    int_const(self.out, I64, *scale as i64);
                    self.out.push(0x7e); // i64.mul
                }
                if *bias != 0 {
                    int_const(self.out, I64, *bias as i64);
                    self.out.push(0x7c); // i64.add
                }
                if *clamp_negative {
                    index(self.out, 0x22, 5); // local.tee 5
                    int_const(self.out, I64, 0);
                    self.out.extend([0x55, 0x04, EMPTY]); // i64.gt_s; if
                    index(self.out, GET, 4);
                    index(self.out, GET, 5);
                    self.out.push(0x7c);
                    index(self.out, SET, 4);
                    self.out.push(END);
                } else {
                    index(self.out, GET, 4);
                    self.out.push(0x7c);
                    index(self.out, SET, 4);
                }
                self.out.push(END); // end if

                index(self.out, GET, 4);
                self.out.push(END);
                if let Some(locations) = &mut self.locations {
                    locations.end_function(self.out.len());
                }
                Ok(true)
            }
            LoopVectorIdiom::ByteCountScan {
                slice_param,
                needle,
                init_cnt,
                ..
            } if first_param == slice_param
                && matches!(elem, Type::Int(IntWidth::U8 | IntWidth::I8)) =>
            {
                let Some(&init_val) = consts.get(init_cnt) else {
                    return Ok(false);
                };
                let needle_imm = consts.get(needle).copied();
                let is_param_needle = needle_imm.is_none()
                    && self.func.params.len() == 2
                    && self.func.params[1].0 == *needle;
                if needle_imm.is_none() && !is_param_needle {
                    return Ok(false);
                }
                if needle_imm.is_some() && self.func.params.len() != 1 {
                    return Ok(false);
                }
                let view = self.types.view_repr(elem)?;
                let WasmType::Ref(arr_heap) = self.types.array_repr(elem)? else {
                    return Ok(false);
                };
                let base = self.func.params.len();
                let l_arr = base;
                let l_i = base + 1;
                let l_end = base + 2;
                let l_nb = base + 3;
                let l_cnt = base + 4;
                let l_vneedle = base + 5;
                // 4 local groups: 1 ref, 3 i32, 1 i64, 1 v128
                uleb(self.out, 4);
                uleb(self.out, 1);
                self.value_type(WasmType::Ref(arr_heap), true);
                uleb(self.out, 3);
                self.out.push(I32);
                uleb(self.out, 1);
                self.out.push(I64);
                uleb(self.out, 1);
                self.out.push(V128);

                if let Some(locations) = &mut self.locations {
                    locations.begin_function(&self.func.name, &self.func.param_names, self.out.len());
                }
                self.view_field(0, view, VIEW_OWNER);
                index(self.out, SET, l_arr);
                self.view_field(0, view, VIEW_START);
                index(self.out, SET, l_i);
                index(self.out, GET, l_i);
                self.view_field(0, view, VIEW_LENGTH);
                self.out.push(0x6a);
                index(self.out, SET, l_end);
                if let Some(imm) = needle_imm {
                    int_const(self.out, I32, imm & 0xFF);
                } else {
                    index(self.out, GET, 1);
                    int_const(self.out, I32, 0xFF);
                    self.out.push(0x71); // i32.and
                }
                index(self.out, 0x22, l_nb); // local.tee l_nb
                simd_op(self.out, 15); // i8x16.splat
                index(self.out, SET, l_vneedle);
                int_const(self.out, I64, init_val);
                index(self.out, SET, l_cnt);

                // 16-byte i8x16.eq + i8x16.bitmask + i32.popcnt SIMD loop
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
                index(self.out, GET, l_end);
                index(self.out, GET, l_i);
                self.out.push(0x6b); // i32.sub
                int_const(self.out, I32, 16);
                self.out.extend([0x49, 0x0d, 1]); // i32.lt_u; br_if 1
                simd_op(self.out, 12); // v128.const 0
                self.out.extend_from_slice(&[0u8; 16]);
                for lane in 0u8..16 {
                    index(self.out, GET, l_arr);
                    index(self.out, GET, l_i);
                    if lane > 0 {
                        int_const(self.out, I32, i64::from(lane));
                        self.out.push(0x6a);
                    }
                    self.gc_index(ARRAY_GET_U, arr_heap);
                    simd_op(self.out, 23); // i8x16.replace_lane
                    self.out.push(lane);
                }
                index(self.out, GET, l_vneedle);
                simd_op(self.out, 35); // i8x16.eq
                simd_op(self.out, 100); // i8x16.bitmask
                self.out.push(0x69); // i32.popcnt
                self.out.push(0xad); // i64.extend_i32_u
                index(self.out, GET, l_cnt);
                self.out.push(0x7c); // i64.add
                index(self.out, SET, l_cnt);
                index(self.out, GET, l_i);
                int_const(self.out, I32, 16);
                self.out.push(0x6a);
                index(self.out, SET, l_i);
                self.out.extend([0x0c, 0, END, END]);

                // Scalar tail loop
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
                index(self.out, GET, l_i);
                index(self.out, GET, l_end);
                self.out.extend([0x4f, 0x0d, 1]); // i32.ge_u; br_if 1
                index(self.out, GET, l_arr);
                index(self.out, GET, l_i);
                self.gc_index(ARRAY_GET_U, arr_heap);
                index(self.out, GET, l_nb);
                self.out.push(0x46); // i32.eq
                self.out.push(0xad); // i64.extend_i32_u
                index(self.out, GET, l_cnt);
                self.out.push(0x7c);
                index(self.out, SET, l_cnt);
                index(self.out, GET, l_i);
                int_const(self.out, I32, 1);
                self.out.push(0x6a);
                index(self.out, SET, l_i);
                self.out.extend([0x0c, 0, END, END]);

                index(self.out, GET, l_cnt);
                self.out.push(END);
                if let Some(locations) = &mut self.locations {
                    locations.end_function(self.out.len());
                }
                Ok(true)
            }
            LoopVectorIdiom::ByteSumReduction {
                slice_param,
                init_acc,
                ..
            } if self.func.params.len() == 1
                && first_param == slice_param
                && *elem == Type::Int(IntWidth::U8) =>
            {
                let Some(&init_val) = consts.get(init_acc) else {
                    return Ok(false);
                };
                let view = self.types.view_repr(elem)?;
                let WasmType::Ref(arr_heap) = self.types.array_repr(elem)? else {
                    return Ok(false);
                };
                // Locals: param 0 = view;
                // 1 = arr, 2 = i (i32), 3 = end (i32), 4 = acc (i64), 5 = vacc (v128), 6 = vtmp (v128)
                uleb(self.out, 4);
                uleb(self.out, 1);
                self.value_type(WasmType::Ref(arr_heap), true);
                uleb(self.out, 2);
                self.out.push(I32);
                uleb(self.out, 1);
                self.out.push(I64);
                uleb(self.out, 2);
                self.out.push(V128);

                if let Some(locations) = &mut self.locations {
                    locations.begin_function(&self.func.name, &self.func.param_names, self.out.len());
                }
                self.view_field(0, view, VIEW_OWNER);
                index(self.out, SET, 1);
                self.view_field(0, view, VIEW_START);
                index(self.out, SET, 2);
                index(self.out, GET, 2);
                self.view_field(0, view, VIEW_LENGTH);
                self.out.push(0x6a);
                index(self.out, SET, 3);
                simd_op(self.out, 12); // v128.const [init_val, 0]
                self.out.extend_from_slice(&init_val.to_le_bytes());
                self.out.extend_from_slice(&0u64.to_le_bytes());
                index(self.out, SET, 5);

                // 16-byte SIMD loop: i16x8.extadd_pairwise_i8x16_u -> i32x4.extadd_pairwise_i16x8_u -> i64x2
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
                index(self.out, GET, 3);
                index(self.out, GET, 2);
                self.out.push(0x6b);
                int_const(self.out, I32, 16);
                self.out.extend([0x49, 0x0d, 1]);
                simd_op(self.out, 12);
                self.out.extend_from_slice(&[0u8; 16]);
                for lane in 0u8..16 {
                    index(self.out, GET, 1);
                    index(self.out, GET, 2);
                    if lane > 0 {
                        int_const(self.out, I32, i64::from(lane));
                        self.out.push(0x6a);
                    }
                    self.gc_index(ARRAY_GET_U, arr_heap);
                    simd_op(self.out, 23); // i8x16.replace_lane
                    self.out.push(lane);
                }
                simd_op(self.out, 125); // i16x8.extadd_pairwise_i8x16_u
                simd_op(self.out, 127); // i32x4.extadd_pairwise_i16x8_u
                index(self.out, 0x22, 6); // local.tee 6 (vtmp)
                simd_op(self.out, 201); // i64x2.extend_low_i32x4_u
                index(self.out, GET, 6);
                simd_op(self.out, 202); // i64x2.extend_high_i32x4_u
                simd_op(self.out, 206); // i64x2.add
                index(self.out, GET, 5);
                simd_op(self.out, 206); // i64x2.add
                index(self.out, SET, 5);
                index(self.out, GET, 2);
                int_const(self.out, I32, 16);
                self.out.push(0x6a);
                index(self.out, SET, 2);
                self.out.extend([0x0c, 0, END, END]);

                // Horizontal reduce vacc -> acc
                index(self.out, GET, 5);
                simd_op(self.out, 29);
                self.out.push(0);
                index(self.out, GET, 5);
                simd_op(self.out, 29);
                self.out.push(1);
                self.out.push(0x7c);
                index(self.out, SET, 4);

                // Scalar tail
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
                index(self.out, GET, 2);
                index(self.out, GET, 3);
                self.out.extend([0x4f, 0x0d, 1]);
                index(self.out, GET, 1);
                index(self.out, GET, 2);
                self.gc_index(ARRAY_GET_U, arr_heap);
                self.out.push(0xad); // i64.extend_i32_u
                index(self.out, GET, 4);
                self.out.push(0x7c);
                index(self.out, SET, 4);
                index(self.out, GET, 2);
                int_const(self.out, I32, 1);
                self.out.push(0x6a);
                index(self.out, SET, 2);
                self.out.extend([0x0c, 0, END, END]);

                index(self.out, GET, 4);
                self.out.push(END);
                if let Some(locations) = &mut self.locations {
                    locations.end_function(self.out.len());
                }
                Ok(true)
            }
            LoopVectorIdiom::ByteFindScan {
                slice_param,
                needle,
                not_found,
                ..
            } if first_param == slice_param && *elem == Type::Int(IntWidth::U8) => {
                let needle_imm = consts.get(needle).copied();
                let is_param_needle = needle_imm.is_none()
                    && self.func.params.len() == 2
                    && self.func.params[1].0 == *needle;
                if needle_imm.is_none() && !is_param_needle {
                    return Ok(false);
                }
                if needle_imm.is_some() && self.func.params.len() != 1 {
                    return Ok(false);
                }
                let nf_imm = consts.get(not_found).copied();
                let nf_is_len = self.func.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                    i.result == *not_found
                        && matches!(i.op, InstOp::SliceLen(s) if s == *slice_param)
                });
                if nf_imm.is_none() && !nf_is_len {
                    return Ok(false);
                }
                let view = self.types.view_repr(elem)?;
                let WasmType::Ref(arr_heap) = self.types.array_repr(elem)? else {
                    return Ok(false);
                };
                let base = self.func.params.len();
                let l_arr = base;
                let l_start = base + 1;
                let l_i = base + 2;
                let l_end = base + 3;
                let l_nb = base + 4;
                let l_mask = base + 5;
                let l_vneedle = base + 6;
                // 3 local groups: 1 ref, 5 i32, 1 v128
                uleb(self.out, 3);
                uleb(self.out, 1);
                self.value_type(WasmType::Ref(arr_heap), true);
                uleb(self.out, 5);
                self.out.push(I32);
                uleb(self.out, 1);
                self.out.push(V128);

                if let Some(locations) = &mut self.locations {
                    locations.begin_function(&self.func.name, &self.func.param_names, self.out.len());
                }
                self.view_field(0, view, VIEW_OWNER);
                index(self.out, SET, l_arr);
                self.view_field(0, view, VIEW_START);
                index(self.out, 0x22, l_start);
                index(self.out, SET, l_i);
                index(self.out, GET, l_start);
                self.view_field(0, view, VIEW_LENGTH);
                self.out.push(0x6a);
                index(self.out, SET, l_end);
                if let Some(imm) = needle_imm {
                    int_const(self.out, I32, imm & 0xFF);
                } else {
                    index(self.out, GET, 1);
                    int_const(self.out, I32, 0xFF);
                    self.out.push(0x71);
                }
                index(self.out, 0x22, l_nb);
                simd_op(self.out, 15); // i8x16.splat
                index(self.out, SET, l_vneedle);

                // 16-byte SIMD scan: i8x16.eq + i8x16.bitmask + i32.ctz
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
                index(self.out, GET, l_end);
                index(self.out, GET, l_i);
                self.out.push(0x6b);
                int_const(self.out, I32, 16);
                self.out.extend([0x49, 0x0d, 1]);
                simd_op(self.out, 12);
                self.out.extend_from_slice(&[0u8; 16]);
                for lane in 0u8..16 {
                    index(self.out, GET, l_arr);
                    index(self.out, GET, l_i);
                    if lane > 0 {
                        int_const(self.out, I32, i64::from(lane));
                        self.out.push(0x6a);
                    }
                    self.gc_index(ARRAY_GET_U, arr_heap);
                    simd_op(self.out, 23);
                    self.out.push(lane);
                }
                index(self.out, GET, l_vneedle);
                simd_op(self.out, 35); // i8x16.eq
                simd_op(self.out, 100); // i8x16.bitmask
                index(self.out, 0x22, l_mask);
                self.out.extend([0x04, EMPTY]); // if (mask != 0)
                index(self.out, GET, l_i);
                index(self.out, GET, l_start);
                self.out.push(0x6b); // i - start
                index(self.out, GET, l_mask);
                self.out.push(0x68); // i32.ctz
                self.out.push(0x6a); // + ctz
                self.out.push(0xad); // i64.extend_i32_u
                self.out.push(0x0f); // return
                self.out.push(END);
                index(self.out, GET, l_i);
                int_const(self.out, I32, 16);
                self.out.push(0x6a);
                index(self.out, SET, l_i);
                self.out.extend([0x0c, 0, END, END]);

                // Scalar tail
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
                index(self.out, GET, l_i);
                index(self.out, GET, l_end);
                self.out.extend([0x4f, 0x0d, 1]);
                index(self.out, GET, l_arr);
                index(self.out, GET, l_i);
                self.gc_index(ARRAY_GET_U, arr_heap);
                index(self.out, GET, l_nb);
                self.out.extend([0x46, 0x04, EMPTY]); // i32.eq; if
                index(self.out, GET, l_i);
                index(self.out, GET, l_start);
                self.out.push(0x6b);
                self.out.push(0xad);
                self.out.push(0x0f); // return
                self.out.push(END);
                index(self.out, GET, l_i);
                int_const(self.out, I32, 1);
                self.out.push(0x6a);
                index(self.out, SET, l_i);
                self.out.extend([0x0c, 0, END, END]);

                // Not found
                if let Some(imm) = nf_imm {
                    int_const(self.out, I64, imm);
                } else {
                    self.view_field(0, view, VIEW_LENGTH);
                    self.out.push(0xad);
                }
                self.out.push(END);
                if let Some(locations) = &mut self.locations {
                    locations.end_function(self.out.len());
                }
                Ok(true)
            }
            LoopVectorIdiom::U64AffineTransform {
                dst,
                src,
                backward,
                scale,
                bias,
                ..
            } if self.func.params.len() == 2
                && !*backward
                && matches!(elem, Type::Int(w) if w.bits() == 64) =>
            {
                let dst_param = if self.func.params[0].0 == *dst {
                    0
                } else if self.func.params[1].0 == *dst {
                    1
                } else {
                    return Ok(false);
                };
                let src_param = 1 - dst_param;
                if self.func.params[src_param].0 != *src {
                    return Ok(false);
                }
                let view = self.types.view_repr(elem)?;
                let WasmType::Ref(arr_heap) = self.types.array_repr(elem)? else {
                    return Ok(false);
                };
                // Locals: params 0, 1;
                // 2 = dst_arr, 3 = src_arr;
                // 4 = di, 5 = si, 6 = len, 7 = k (i32);
                // 8 = vtmp, 9 = vscale, 10 = vbias (v128)
                uleb(self.out, 3);
                uleb(self.out, 2);
                self.value_type(WasmType::Ref(arr_heap), true);
                uleb(self.out, 4);
                self.out.push(I32);
                uleb(self.out, 3);
                self.out.push(V128);

                if let Some(locations) = &mut self.locations {
                    locations.begin_function(&self.func.name, &self.func.param_names, self.out.len());
                }
                self.view_field(dst_param, view, VIEW_OWNER);
                index(self.out, SET, 2);
                self.view_field(src_param, view, VIEW_OWNER);
                index(self.out, SET, 3);
                self.view_field(dst_param, view, VIEW_START);
                index(self.out, SET, 4);
                self.view_field(src_param, view, VIEW_START);
                index(self.out, SET, 5);
                self.view_field(src_param, view, VIEW_LENGTH);
                index(self.out, SET, 6);

                // Bounds check: if dst.len < src.len -> fall through to scalar bounds-raising loop
                // Wait: raise exact BoundsError if dst.len < src.len!
                self.view_field(dst_param, view, VIEW_LENGTH);
                index(self.out, GET, 6);
                self.out.push(0x49); // i32.lt_u
                self.raise_text_if("BoundsError: affine transform destination shorter than source")?;

                if *scale != 1 {
                    int_const(self.out, I64, *scale as i64);
                    simd_op(self.out, 18); // i64x2.splat
                    index(self.out, SET, 9);
                }
                if *bias != 0 {
                    int_const(self.out, I64, *bias as i64);
                    simd_op(self.out, 18); // i64x2.splat
                    index(self.out, SET, 10);
                }
                int_const(self.out, I32, 0);
                index(self.out, SET, 7);

                // Safe SIMD condition: different backing arrays OR di <= si OR (di - si) >= len
                index(self.out, GET, 2);
                index(self.out, GET, 3);
                self.out.extend([0xd3, 0x45]); // ref.eq; i32.eqz (disjoint arrays)
                index(self.out, GET, 4);
                index(self.out, GET, 5);
                self.out.push(0x4d); // di <= si
                self.out.push(0x72); // i32.or
                index(self.out, GET, 4);
                index(self.out, GET, 5);
                self.out.push(0x6b); // di - si
                index(self.out, GET, 6);
                self.out.push(0x4f); // (di - si) >= len
                self.out.extend([0x72, 0x04, EMPTY]); // i32.or; if safe_for_simd

                // 2-lane i64x2 SIMD loop while (len - k) >= 2
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
                index(self.out, GET, 6);
                index(self.out, GET, 7);
                self.out.push(0x6b);
                int_const(self.out, I32, 2);
                self.out.extend([0x49, 0x0d, 1]);
                simd_op(self.out, 12);
                self.out.extend_from_slice(&[0u8; 16]);
                index(self.out, GET, 3);
                index(self.out, GET, 5);
                index(self.out, GET, 7);
                self.out.push(0x6a);
                self.gc_index(ARRAY_GET, arr_heap);
                simd_op(self.out, 30);
                self.out.push(0);
                index(self.out, GET, 3);
                index(self.out, GET, 5);
                index(self.out, GET, 7);
                self.out.push(0x6a);
                int_const(self.out, I32, 1);
                self.out.push(0x6a);
                self.gc_index(ARRAY_GET, arr_heap);
                simd_op(self.out, 30);
                self.out.push(1);
                if *scale != 1 {
                    index(self.out, GET, 9);
                    simd_op(self.out, 213); // i64x2.mul
                }
                if *bias != 0 {
                    index(self.out, GET, 10);
                    simd_op(self.out, 206); // i64x2.add
                }
                index(self.out, SET, 8);
                index(self.out, GET, 2);
                index(self.out, GET, 4);
                index(self.out, GET, 7);
                self.out.push(0x6a);
                index(self.out, GET, 8);
                simd_op(self.out, 29);
                self.out.push(0);
                self.gc_index(ARRAY_SET, arr_heap);
                index(self.out, GET, 2);
                index(self.out, GET, 4);
                index(self.out, GET, 7);
                self.out.push(0x6a);
                int_const(self.out, I32, 1);
                self.out.push(0x6a);
                index(self.out, GET, 8);
                simd_op(self.out, 29);
                self.out.push(1);
                self.gc_index(ARRAY_SET, arr_heap);
                index(self.out, GET, 7);
                int_const(self.out, I32, 2);
                self.out.push(0x6a);
                index(self.out, SET, 7);
                self.out.extend([0x0c, 0, END, END]);
                self.out.push(END); // end if safe_for_simd

                // Scalar tail (or full aliased forward scalar loop)
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
                index(self.out, GET, 7);
                index(self.out, GET, 6);
                self.out.extend([0x4f, 0x0d, 1]);
                index(self.out, GET, 2);
                index(self.out, GET, 4);
                index(self.out, GET, 7);
                self.out.push(0x6a);
                index(self.out, GET, 3);
                index(self.out, GET, 5);
                index(self.out, GET, 7);
                self.out.push(0x6a);
                self.gc_index(ARRAY_GET, arr_heap);
                if *scale != 1 {
                    int_const(self.out, I64, *scale as i64);
                    self.out.push(0x7e);
                }
                if *bias != 0 {
                    int_const(self.out, I64, *bias as i64);
                    self.out.push(0x7c);
                }
                self.gc_index(ARRAY_SET, arr_heap);
                index(self.out, GET, 7);
                int_const(self.out, I32, 1);
                self.out.push(0x6a);
                index(self.out, SET, 7);
                self.out.extend([0x0c, 0, END, END]);

                self.out.push(END);
                if let Some(locations) = &mut self.locations {
                    locations.end_function(self.out.len());
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn declare_locals(&mut self, dom: &DomTree) -> Result<()> {
        let env = usize::from(self.func.is_closure_fn);
        self.locals = usize::from(self.func.is_closure_fn && !self.flat);
        for (idx, (id, ty)) in self.func.params[env..].iter().enumerate() {
            let repr = self.types.repr(ty)?;
            let local = repr.map(|_| { let i = self.locals; self.locals += 1; i });
            let nullable_param = matches!(repr, Some(WasmType::Ref(_)))
                && self.func.optional_payload_params.contains(&((env + idx) as u32));
            self.values.insert(*id, Value { ty, local, null: false, nullable_param, array_ptr: None });
        }
        let capture_base = self.locals;
        if self.flat {
            self.locals += self.funcs.flat_captures[&self.func.id].iter().filter(|(_, slot)| slot.is_some()).count();
        }
        self.param_count = self.locals;
        let materialized = self.plan_calls(dom);
        let mut group_ids = HashMap::new();
        let mut groups = Vec::<(WasmType, usize)>::new();
        let mut assigned = Vec::new();
        let mut load_environment = false;
        let mut text_scan = false;
        let mut has_str_from_bytes = false;
        let mut catches_exception = false;
        let mut uses_platform = false;
        for &id in &dom.rpo {
            let block = self.func.block(id);
            let returned = returned_call(block);
            for (value, ty, op) in block.params.iter().map(|(v, t)| (*v, t, None))
                .chain(block.insts.iter().map(|i| (i.result, &i.ty, Some(&i.op))))
            {
                let null = matches!(op, Some(InstOp::Const(SsaConst::NullRef)));
                if let Some(InstOp::LoadCapture { env_ptr, index }) = op {
                    if self.flat {
                        let local = self.capture_param(*env_ptr, *index as usize, ty)?.map(|slot| capture_base + slot);
                        self.values.insert(value, Value { ty, local, null, nullable_param: false, array_ptr: None });
                        continue;
                    }
                    load_environment |= *ty != Type::Unit;
                }
                let erased = match op {
                    Some(InstOp::Const(SsaConst::FuncRef(_))) => !materialized.contains(&value),
                    Some(InstOp::Copy(_)) => self.call_sites.contains_key(&value),
                    Some(InstOp::MakeClosure { func, captures }) if !materialized.contains(&value) => {
                        let target = self.funcs.target(*func)?;
                        target.can_lift_captures(captures.len()) && captures.iter().all(|id| {
                            self.values.get(id).is_some_and(|v| !v.null && !v.nullable_param && v.array_ptr.is_none() && *v.ty != Type::Never)
                        })
                    }
                    _ => returned == Some(value),
                };
                if erased {
                    self.values.insert(value, Value { ty, local: None, null, nullable_param: false, array_ptr: None });
                    continue;
                }
                if let Some(InstOp::Intrinsic { op: iop, .. }) = op {
                    uses_platform |= platform_op_code(*iop).is_some();
                }
                text_scan |= matches!(
                    op,
                    Some(InstOp::Intrinsic {
                        op: Intrinsic::StrCharCount
                            | Intrinsic::StrLt
                            | Intrinsic::StrStartsWith
                            | Intrinsic::StrEndsWith
                            | Intrinsic::StrContains
                            | Intrinsic::StrIndexOf
                            | Intrinsic::StrTrim
                            | Intrinsic::StrFromChar
                            | Intrinsic::StrFromBytes
                            | Intrinsic::StrParseI64
                            | Intrinsic::SliceFill,
                        ..
                    })
                );
                if matches!(op, Some(InstOp::Intrinsic { op: Intrinsic::StrFromBytes, .. })) {
                    has_str_from_bytes = true;
                }
                catches_exception |= matches!(op, Some(InstOp::TryCatch { .. }));
                let array_ptr = match op {
                    Some(InstOp::SliceDataPtr { slice, elem_stride }) => {
                        let input = self.value(*slice)?;
                        if input.null {
                            return Err("array data pointer cannot use an uninitialized value".into());
                        }
                        sequence_type(input.ty).then_some(ArrayAddress {
                            sequence: input.ty, stride: *elem_stride, source: *slice,
                        })
                    }
                    _ => None,
                };
                let repr = if array_ptr.is_some() { Ok(None) } else { self.types.repr(ty) };
                let kind = if op.is_none() {
                    repr.map_err(|err| format!("bb{} parameter %{}: {err}", id.0, value.0))?
                } else {
                    // Diagnose unsupported instruction results at the instruction.
                    repr.ok().flatten()
                };
                if let Some(kind) = kind.filter(|_| !null) {
                    let group = *group_ids.entry(kind).or_insert_with(|| {
                        groups.push((kind, 0));
                        groups.len() - 1
                    });
                    let count = &mut groups[group].1;
                    assigned.push((value, group, *count));
                    *count += 1;
                }
                self.values.insert(value, Value { ty, local: None, null, nullable_param: false, array_ptr });
            }
        }
        let load_environment = load_environment && self.func.is_closure_fn;
        uleb(
            self.out,
            groups.len()
                + usize::from(load_environment)
                + usize::from(text_scan)
                + usize::from(has_str_from_bytes)
                + usize::from(catches_exception)
                + usize::from(uses_platform),
        );
        for (kind, count) in &mut groups {
            uleb(self.out, *count);
            self.value_type(*kind, true); // Wasm locals need a default value
            let base = self.locals;
            self.locals += *count;
            *count = base;
        }
        if load_environment {
            let heap = self.funcs.closures.get(&self.func.id).ok_or("missing closure layout")?.heap;
            self.out.push(1);
            self.value_type(WasmType::Ref(heap), false);
            self.environment = Some(self.locals);
            self.locals += 1;
        }
        if text_scan {
            self.out.extend([5, I32]); // five scratch i32 locals for string/slice scans & lossy UTF-8
            self.text_index = Some(self.locals);
            self.locals += 5;
        }
        if has_str_from_bytes {
            uleb(self.out, 1);
            let heap = self.types.string_heap();
            self.value_type(WasmType::Ref(heap), true);
            self.str_tmp = Some(self.locals);
            self.locals += 1;
        }
        if catches_exception {
            uleb(self.out, 1);
            let heap = self.types.intern(Composite::AnyBox);
            self.value_type(WasmType::Ref(heap), false);
            self.caught = Some(self.locals);
            self.locals += 1;
        }
        if uses_platform {
            self.out.extend([1, I64]);
            self.platform_status = Some(self.locals);
            self.locals += 1;
        }
        for (value, group, offset) in assigned {
            self.values.get_mut(&value).unwrap().local = Some(groups[group].1 + offset);
        }
        Ok(())
    }

    // Dominator-tree layout in reverse postorder, following Ramsey, “Beyond
    // Relooper” (https://doi.org/10.1145/3547621). A block wraps the code before
    // a forward target, and a loop wraps the subtree of a dominating backedge
    // target. Unlike Ramsey's inline arms we lay out siblings as a sequence;
    // only the first child can be reached by fallthrough from its parent.
    fn emit_tree(&mut self, dom: &DomTree, headers: &[bool]) -> Result<bool> {
        enum Event { Node(BlockId), End(BlockId) }
        let mut pending = vec![Event::Node(BlockId(0))];
        let mut ends_with_loop = false;
        while let Some(event) = pending.pop() {
            let id = match event {
                Event::End(id) => {
                    self.close_label(id);
                    ends_with_loop = true;
                    continue;
                }
                Event::Node(id) => id,
            };
            ends_with_loop = false;
            if headers[id.0 as usize] {
                self.open_label(0x03, id); // loop
                pending.push(Event::End(id));
            }
            let block = self.func.block(id);
            let children = dom.children_of(id);
            let fallthrough = children.first().copied().filter(|child| match &block.term {
                Terminator::Jump { target, .. } => child == target,
                Terminator::Branch { then_bb, else_bb, .. } => child == then_bb || child == else_bb,
                _ => false,
            });
            for &child in children.iter().rev() {
                pending.push(Event::Node(child));
                if Some(child) != fallthrough {
                    self.open_label(0x02, child); // block
                    pending.push(Event::End(child));
                }
            }
            let returned = returned_call(block);
            for inst in &block.insts {
                let start = self.out.len();
                self.instruction(inst, returned == Some(inst.result)).map_err(|err| format!("bb{} value %{}: {err}", id.0, inst.result.0))?;
                if let Some(locations) = &mut self.locations {
                    locations.record(start, self.out.len(), inst.origin);
                }
            }
            if let Some(value) = returned {
                self.expect(value, &self.func.ret_ty)?;
                continue;
            }
            let start = self.out.len();
            self.terminator(&block.term, fallthrough).map_err(|err| format!("bb{}: {err}", id.0))?;
            if let (Some(locations), Some(origin)) = (&mut self.locations, block.term.tail_origin()) {
                locations.record(start, self.out.len(), origin);
            }
        }
        Ok(ends_with_loop)
    }

    fn open_label(&mut self, opcode: u8, target: BlockId) {
        self.labels[target.0 as usize] = Some(self.depth);
        self.depth += 1;
        self.out.extend([opcode, EMPTY]);
    }

    fn close_label(&mut self, target: BlockId) {
        self.labels[target.0 as usize] = None;
        self.depth -= 1;
        self.out.push(END);
    }

    fn branch(&mut self, op: u8, target: BlockId, inside_if: bool) -> Result<()> {
        let label = self.labels[target.0 as usize].ok_or_else(|| format!("bb{} is not an enclosing branch target", target.0))?;
        index(self.out, op, self.depth - label - 1 + usize::from(inside_if));
        Ok(())
    }

    fn value(&self, id: ValueId) -> Result<Value<'a>> {
        self.values.get(&id).copied().ok_or_else(|| format!("undefined SSA value %{}", id.0))
    }

    fn get(&mut self, id: ValueId) -> Result<()> {
        let value = self.value(id)?;
        if value.array_ptr.is_some() {
            return Err("array data pointer may only be used for an unchecked array access".into());
        }
        if value.null && *value.ty != Type::Unit {
            return Err("uninitialized value may only be used to allocate a recursive closure".into());
        }
        if !value.push_local(self.out, self.param_count) && self.types.repr(value.ty)?.is_some() {
            return Err(format!("value %{} requires a materialized Wasm local", id.0));
        }
        Ok(())
    }

    fn expect(&self, id: ValueId, ty: &Type) -> Result<()> {
        let actual = self.value(id)?.ty;
        if !compatible(actual, ty, self.types.definitions()) {
            return Err(format!("value %{} has type {actual:?}; expected {ty:?}", id.0));
        }
        Ok(())
    }

    fn edge_values(&mut self, target: BlockId, args: &[ValueId]) -> Result<()> {
        let params = &self.func.block(target).params;
        if args.len() != params.len() {
            return Err(format!("edge to bb{} passes {} arguments, expected {}", target.0, args.len(), params.len()));
        }
        // Read all old values before writing any destination (including self
        // loops that swap two block parameters). The Wasm stack is the scratch.
        for (&arg, &(param, ref ty)) in args.iter().zip(params) {
            self.expect(arg, ty)?;
            if param != arg {
                self.get(arg)?;
            }
        }
        for (&arg, &(param, _)) in args.iter().zip(params).rev() {
            if param != arg && let Some(local) = self.value(param)?.local {
                index(self.out, SET, local);
            }
        }
        Ok(())
    }

    // Condition is already on the operand stack. Neither edge tuple is allowed
    // to overwrite locals until its own condition is known to be taken.
    fn conditional_edge(&mut self, target: BlockId, args: &[ValueId]) -> Result<()> {
        if args.is_empty() {
            self.edge_values(target, args)?;
            self.branch(0x0d, target, false) // br_if
        } else {
            self.out.extend([0x04, EMPTY]); // if
            self.edge_values(target, args)?;
            self.branch(0x0c, target, true)?;
            self.out.push(END);
            Ok(())
        }
    }

    fn terminator(&mut self, term: &Terminator, fallthrough: Option<BlockId>) -> Result<()> {
        match term {
            Terminator::Jump { target, args } => {
                self.edge_values(*target, args)?;
                if Some(*target) != fallthrough {
                    self.branch(0x0c, *target, false)?;
                }
            }
            Terminator::Branch { cond, then_bb, then_args, else_bb, else_args } => {
                self.expect(*cond, &Type::Bool)?;
                self.get(*cond)?;
                if Some(*then_bb) == fallthrough && then_bb == else_bb {
                    self.out.extend([0x04, EMPTY]);
                    self.edge_values(*then_bb, then_args)?;
                    self.out.push(0x05);
                    self.edge_values(*else_bb, else_args)?;
                    self.out.push(END);
                } else if Some(*then_bb) == fallthrough {
                    self.out.push(0x45); // i32.eqz: branch only on false
                    self.conditional_edge(*else_bb, else_args)?;
                    self.edge_values(*then_bb, then_args)?;
                } else {
                    self.conditional_edge(*then_bb, then_args)?;
                    self.edge_values(*else_bb, else_args)?;
                    if Some(*else_bb) != fallthrough {
                        self.branch(0x0c, *else_bb, false)?;
                    }
                }
            }
            Terminator::Switch { scrutinee, cases, default } => {
                let ty = self.value(*scrutinee)?.ty;
                let (kind, signed) = match ty {
                    Type::Int(w) => (int_repr(*w), w.is_signed()),
                    Type::Bool | Type::Char => (I32, false),
                    _ => return Err(format!("unsupported Switch scrutinee type {ty:?}")),
                };
                // Upgrade dense multi-case switches to O(1) Wasm `br_table` when keys span <= 256 slots.
                let mut use_br_table = None;
                if cases.len() >= 3 {
                    let keys: Vec<i64> = cases
                        .iter()
                        .map(|(k, _, _)| if signed { i64::from(*k as i32) } else { i64::from(*k) })
                        .collect();
                    let min_k = *keys.iter().min().unwrap();
                    let max_k = *keys.iter().max().unwrap();
                    let span = max_k.checked_sub(min_k).and_then(|d| usize::try_from(d).ok()).and_then(|d| d.checked_add(1));
                    if let Some(span) = span
                        && span <= 256
                        && cases.len() * 4 >= span
                    {
                        let mut seen = HashSet::with_capacity(cases.len());
                        if keys.iter().all(|&k| seen.insert(k)) {
                            use_br_table = Some((min_k, max_k, span, keys));
                        }
                    }
                }
                if let Some((min_k, max_k, span, keys)) = use_br_table {
                    let n = cases.len();
                    let mut table = vec![n; span];
                    for (case_idx, &k) in keys.iter().enumerate() {
                        table[(k - min_k) as usize] = case_idx;
                    }
                    // Open N+1 nested blocks: outermost = default (index N), innermost = case 0 (index 0).
                    for _ in 0..=n {
                        self.out.extend([0x02, EMPTY]);
                        self.depth += 1;
                    }
                    if kind == I64 {
                        // Guard I64 range before narrowing to I32 table index: if scrutinee < min_k || scrutinee > max_k -> br default (n)
                        self.get(*scrutinee)?;
                        int_const(self.out, I64, min_k);
                        self.out.push(if signed { 0x53 } else { 0x54 }); // lt_s / lt_u
                        self.get(*scrutinee)?;
                        int_const(self.out, I64, max_k);
                        self.out.push(if signed { 0x55 } else { 0x56 }); // gt_s / gt_u
                        self.out.push(0x72); // i32.or
                        index(self.out, 0x0d, n); // br_if default
                        self.get(*scrutinee)?;
                        if min_k != 0 {
                            int_const(self.out, I64, min_k);
                            self.out.push(0x7d); // i64.sub
                        }
                        self.out.push(0xa7); // i32.wrap_i64
                    } else {
                        self.get(*scrutinee)?;
                        if min_k != 0 {
                            int_const(self.out, I32, min_k);
                            self.out.push(0x6b); // i32.sub (unsigned wrap maps out-of-range keys >= span -> default!)
                        }
                    }
                    self.out.push(0x0e); // br_table
                    uleb(self.out, span);
                    for entry in table {
                        uleb(self.out, entry);
                    }
                    uleb(self.out, n); // default target
                    for (_, target, args) in cases {
                        self.out.push(END);
                        self.depth -= 1;
                        self.edge_values(*target, args)?;
                        self.branch(0x0c, *target, false)?;
                    }
                    self.out.push(END);
                    self.depth -= 1;
                    self.edge_values(default.0, &default.1)?;
                    self.branch(0x0c, default.0, false)?;
                } else {
                    for (key, target, args) in cases {
                        self.get(*scrutinee)?;
                        // Switch keys are u32 encodings (e.g. 0xffffffff for -1 on i32).
                        let key = if signed { i64::from(*key as i32) } else { i64::from(*key) };
                        int_const(self.out, kind, key);
                        self.out.push(if kind == I32 { 0x46 } else { 0x51 }); // eq
                        self.conditional_edge(*target, args)?;
                    }
                    self.edge_values(default.0, &default.1)?;
                    self.branch(0x0c, default.0, false)?;
                }
            }
            Terminator::Return(v) => {
                self.expect(*v, &self.func.ret_ty)?;
                if self.func.ret_ty == Type::Never {
                    self.out.push(UNREACHABLE);
                } else {
                    self.get(*v)?;
                    self.out.push(0x0f);
                }
            }
            Terminator::TailCallDirect { func, args, .. } => self.call(*func, args, &self.func.ret_ty, true)?,
            Terminator::Unreachable => self.out.push(UNREACHABLE),
            Terminator::TailCallIndirect { callee, args, .. } => self.call_indirect(*callee, args, &self.func.ret_ty, true)?,
            Terminator::Raise(value) => {
                self.expect(*value, &Type::Any)?;
                self.get(*value)?;
                self.throw_exception();
            }
        }
        Ok(())
    }

    fn call(&mut self, id: FuncId, args: &[ValueId], result: &Type, tail: bool) -> Result<()> {
        let target = self.funcs.target(id)?;
        if target.is_closure_fn {
            return Err(format!("direct call to closure entry '{}' requires a runtime environment", target.name));
        }
        if target.ret_ty == Type::Never {
            self.types.repr(result)?;
        } else if !compatible(&target.ret_ty, result, self.types.definitions()) {
            return Err(format!("{} to '{}' returns {:?}, expected {result:?}", if tail { "TailCallDirect" } else { "CallDirect" }, target.name, target.ret_ty));
        }
        if args.len() != target.params.len() {
            return Err(format!("call to '{}' passes {} arguments, expected {}", target.name, args.len(), target.params.len()));
        }
        for (arg_idx, (&arg, (_, ty))) in args.iter().zip(&target.params).enumerate() {
            self.expect(arg, ty)?;
            self.argument(arg, target.optional_payload_params.contains(&(arg_idx as u32)))?;
        }
        self.direct_transfer(target, tail, false);
        Ok(())
    }

    fn direct_transfer(&mut self, target: &'a SsaFunction, tail: bool, flat: bool) {
        let object_tail = tail && self.relocations.is_some();
        let result = if tail && !object_tail { self.wasm_result } else { None };
        let i = self.funcs.intern_body(target, result, flat);
        self.out.push(if tail { RETURN_CALL } else { CALL });
        let kind = if object_tail && target.ret_ty == Type::Never { RelocKind::NeverTail } else { RelocKind::Function };
        self.reloc_index(kind, i);
        if !tail && target.ret_ty == Type::Never {
            self.out.push(UNREACHABLE);
        }
    }

    fn instruction(&mut self, inst: &'a SsaInst, tail: bool) -> Result<()> {
        match &inst.op {
            InstOp::Const(SsaConst::FuncRef(func)) => self.function_value(*func, &inst.ty, inst.result)?,
            InstOp::Const(c) => self.constant(c, &inst.ty)?,
            InstOp::Copy(v) => {
                self.expect(*v, &inst.ty)?;
                if self.call_sites.contains_key(&inst.result) {
                    let local = self.value(*v)?.local;
                    self.values.get_mut(&inst.result).unwrap().local = local;
                    return Ok(());
                }
                self.get(*v)?;
            }
            InstOp::Intrinsic { op: Intrinsic::BufFreeze, args }
                if let ([source], Type::FrozenBuffer(elem)) = (args.as_slice(), &inst.ty) =>
            {
                return self.freeze_buffer(*source, inst.result, elem);
            }
            InstOp::Intrinsic { op: Intrinsic::StrConcat, args }
                if let [left, right] = args.as_slice() && inst.ty == Type::String =>
            {
                return self.string_concat(*left, *right, inst.result);
            }
            InstOp::Intrinsic { op: Intrinsic::StrSlice, args }
                if let [text, start, end] = args.as_slice() && inst.ty == Type::String =>
            {
                return self.string_slice(*text, *start, *end, inst.result);
            }
            InstOp::Intrinsic { op: Intrinsic::StrToBytes, args }
                if let [text] = args.as_slice() &&
                    matches!(&inst.ty, Type::Buffer(elem) if **elem == Type::Int(IntWidth::U8)) =>
            {
                self.expect(*text, &Type::String)?;
                let heap = self.types.string_heap();
                return self.copy_array(*text, inst.result, heap, None);
            }
            InstOp::Intrinsic { op: Intrinsic::StrFromBytes, args }
                if let [source] = args.as_slice() && inst.ty == Type::String =>
            {
                return self.string_from_bytes(*source, inst.result);
            }
            InstOp::Intrinsic { op: Intrinsic::StrFromChar, args }
                if let [ch] = args.as_slice() && inst.ty == Type::String =>
            {
                return self.string_from_char(*ch, inst.result);
            }
            InstOp::Intrinsic { op: Intrinsic::StrTrim, args }
                if let [text] = args.as_slice() && inst.ty == Type::String =>
            {
                return self.string_trim(*text, inst.result);
            }
            InstOp::Intrinsic { op, args } => self.intrinsic(*op, args, &inst.ty, inst.result)?,
            InstOp::Select { cond, then_val, else_val } => {
                self.expect(*cond, &Type::Bool)?;
                self.expect(*then_val, &inst.ty)?;
                self.expect(*else_val, &inst.ty)?;
                if let Some(kind) = self.types.repr(&inst.ty)? {
                    self.get(*then_val)?;
                    self.get(*else_val)?;
                    self.get(*cond)?;
                    if matches!(kind, WasmType::Ref(_)) {
                        self.out.extend([0x1c, 1]); // typed select, one result
                        self.value_type(kind, false);
                    } else {
                        self.out.push(0x1b);
                    }
                }
            }
            InstOp::CallDirect { func, args } => self.call(*func, args, &inst.ty, tail)?,
            InstOp::CallIndirect { callee, args } => self.call_indirect(*callee, args, &inst.ty, tail)?,
            InstOp::MakeClosure { func, captures } => self.make_closure(*func, captures, &inst.ty, inst.result)?,
            InstOp::LoadCapture { .. } if self.flat => return Ok(()),
            InstOp::LoadCapture { env_ptr, index } => self.load_capture(*env_ptr, *index as usize, &inst.ty)?,
            InstOp::PatchClosureCapture { closure, index, value } if inst.ty == Type::Unit =>
                self.patch_capture(*closure, *index as usize, *value)?,
            InstOp::AllocRecord { type_id, fields, .. } => self.make_record(*type_id, &inst.ty, fields)?,
            InstOp::AllocSum { type_id, tag, fields, .. } => self.make_sum(*type_id, &inst.ty, *tag, fields)?,
            InstOp::LoadField { obj, offset, ty } if *ty == inst.ty => {
                let (heap, slot, field) = self.record_field(*obj, *offset)?;
                if !compatible(ty, &field.ty, self.types.definitions()) {
                    return Err(format!("record field has type {:?}; expected {ty:?}", field.ty));
                }
                if let Some(slot) = slot {
                    self.get(*obj)?;
                    self.struct_field(struct_get(ty), heap, slot);
                }
            }
            InstOp::StoreField { obj, offset, value, .. } if inst.ty == Type::Unit => {
                let (heap, slot, field) = self.record_field(*obj, *offset)?;
                if !field.mutable { return Err("cannot assign an immutable record field".into()); }
                self.expect(*value, &field.ty)?;
                if let Some(slot) = slot {
                    self.get(*obj)?;
                    self.get(*value)?;
                    self.struct_field(STRUCT_SET, heap, slot);
                }
            }
            InstOp::LoadTag(obj) if inst.ty == Type::Int(IntWidth::U32) => {
                let id = named(self.value(*obj)?.ty)?;
                let (heap, Layout::Sum { .. }) = self.types.layout(id)? else {
                    return Err("LoadTag requires a sum type".into());
                };
                self.get(*obj)?;
                self.struct_field(STRUCT_GET, heap, 0);
            }
            InstOp::LoadVariantField { obj, index, ty } if *ty == inst.ty => {
                let id = named(self.value(*obj)?.ty)?;
                let slot_key = self.types.field_slot_key(ty);
                let (heap, Layout::Sum { slots, .. }) = self.types.layout(id)? else {
                    return Err("LoadVariantField requires a sum type".into());
                };
                if *ty != Type::Unit {
                    let slot = *slots.get(&(*index as usize, slot_key)).ok_or("invalid typed sum field")?;
                    self.get(*obj)?;
                    self.struct_field(struct_get(ty), heap, slot + 1);
                }
            }
            InstOp::LoadGlobal(binding) => {
                if let Some(i) = self.globals.access(*binding, &inst.ty, false, self.types)
                    .map_err(|err| format!("LoadGlobal: {err}"))?
                {
                    self.out.push(0x23);
                    self.reloc_index(RelocKind::Global, i);
                }
            }
            InstOp::StoreGlobal(binding, value) if inst.ty == Type::Unit => {
                let ty = self.value(*value)?.ty;
                if let Some(i) = self.globals.access(*binding, ty, true, self.types)
                    .map_err(|err| format!("StoreGlobal: {err}"))?
                {
                    self.get(*value)?;
                    self.out.push(0x24);
                    self.reloc_index(RelocKind::Global, i);
                }
            }
            InstOp::Box { value, .. } if inst.ty == Type::Any => self.box_value(*value)?,
            InstOp::Expect { value, .. } => self.expect_box(*value, &inst.ty)?,
            InstOp::TryCast { value, target_ty } => self.try_cast(*value, target_ty, &inst.ty)?,
            InstOp::TryCatch { body_closure, handler_closure, error_type } => {
                self.try_catch(*body_closure, *handler_closure, error_type, &inst.ty)?;
            }
            InstOp::CheckedLoad { slice, index, elem_ty } if sequence_type(self.value(*slice)?.ty) => {
                self.array_load(*slice, None, *index, elem_ty, &inst.ty)?;
            }
            InstOp::CheckedStore { slice, index, value, elem_ty } if sequence_type(self.value(*slice)?.ty) => {
                self.array_store(*slice, None, *index, *value, elem_ty, &inst.ty)?;
            }
            InstOp::SliceDataPtr { .. } if self.value(inst.result)?.array_ptr.is_some() => {
                if inst.ty != USIZE {
                    return Err("SliceDataPtr requires a USize result".into());
                }
            }
            InstOp::UncheckedLoad { base_ptr, index, elem_stride, elem_ty }
                if self.value(*base_ptr)?.array_ptr.is_some() =>
            {
                self.array_load(*base_ptr, Some(*elem_stride), *index, elem_ty, &inst.ty)?;
            }
            InstOp::UncheckedStore { base_ptr, index, value, elem_stride, elem_ty }
                if self.value(*base_ptr)?.array_ptr.is_some() =>
            {
                self.array_store(*base_ptr, Some(*elem_stride), *index, *value, elem_ty, &inst.ty)?;
            }
            InstOp::SliceLen(sequence) if sequence_type(self.value(*sequence)?.ty) && inst.ty == USIZE => {
                let value = self.value(*sequence)?;
                if let Some(elem) = slice_element_type(value.ty) {
                    let id = self.types.view_repr(elem)?;
                    self.view_field(value.local.expect("view has a Wasm local"), id, VIEW_LENGTH);
                } else {
                    self.get(*sequence)?;
                    self.out.extend([GC, ARRAY_LEN]);
                }
                self.out.push(0xad); // i64.extend_i32_u
            }
            InstOp::EnterScratch { len, .. } => {
                let Type::ScratchSlice { elem, .. } = &inst.ty else {
                    return Err("EnterScratch requires a ScratchSlice result".into());
                };
                let WasmType::Ref(id) = self.types.array_repr(elem)? else { unreachable!() };
                self.narrow_usize(*len, 1u64 << 32)?;
                self.gc_index(ARRAY_NEW_DEFAULT, id);
            }
            InstOp::ExitScratch => {}
            op => return Err(format!("unsupported instruction {}", inst_name(op))),
        }
        if let Some(local) = self.value(inst.result)?.local {
            index(self.out, SET, local);
            if let InstOp::CheckedLoad { elem_ty, .. } | InstOp::UncheckedLoad { elem_ty, .. } = &inst.op {
                if matches!(self.types.storage_field(elem_ty)?, Some(WasmType::Ref(_))) {
                    index(self.out, GET, local);
                    self.out.push(0xd1); // ref.is_null
                    self.raise_text_if(
                        "NullReferenceError: attempted to read uninitialized reference buffer element",
                    )?;
                }
            }
        }
        Ok(())
    }

    fn make_record(&mut self, id: TypeId, result: &Type, values: &[ValueId]) -> Result<()> {
        if named(result)? != id { return Err("record constructor result type mismatch".into()); }
        let TypeDefKind::Record(record) = concrete_kind(self.types.definition(id)?)? else {
            return Err("AllocRecord requires a record type".into());
        };
        if values.len() != record.fields.len() { return Err("record constructor arity mismatch".into()); }
        let (heap, _) = self.types.layout(id)?;
        for (&value, field) in values.iter().zip(&record.fields) {
            self.expect(value, &field.ty)?;
            self.get(value)?;
        }
        self.gc_index(STRUCT_NEW, heap);
        self.record_gc_alloc_const(16 + (record.fields.len() as i64) * 8);
        Ok(())
    }

    fn record_field(&mut self, obj: ValueId, offset: u32) -> Result<(usize, Option<usize>, &'a flisp_ir::FieldDef)> {
        let id = named(self.value(obj)?.ty)?;
        let TypeDefKind::Record(record) = concrete_kind(self.types.definition(id)?)? else {
            return Err("record field access requires a record type".into());
        };
        // Shared SSA still assigns ordinal*8 to record projections. Decode
        // that operand at the boundary, never the native descriptor/layout.
        let ordinal = (offset / 8) as usize;
        let field = record.fields.get(ordinal).filter(|_| offset % 8 == 0)
            .ok_or("invalid record field ordinal")?;
        let (heap, Layout::Record(slots)) = self.types.layout(id)? else { unreachable!() };
        Ok((heap, slots[ordinal], field))
    }

    fn make_sum(&mut self, id: TypeId, result: &Type, tag: u32, values: &[ValueId]) -> Result<()> {
        if named(result)? != id { return Err("sum constructor result type mismatch".into()); }
        let TypeDefKind::Sum(sum) = concrete_kind(self.types.definition(id)?)? else {
            return Err("AllocSum requires a sum type".into());
        };
        let (variant, source) = sum.variants.iter().enumerate().find(|(_, v)| v.tag == tag)
            .ok_or("invalid sum constructor tag")?;
        if values.len() != source.fields.len() { return Err("sum constructor arity mismatch".into()); }
        for (&value, ty) in values.iter().zip(&source.fields) { self.expect(value, ty)?; }
        let (heap, Layout::Sum { fields, inputs, .. }) = self.types.layout(id)? else { unreachable!() };
        let nfields = fields.len() as i64;
        int_const(self.out, I32, i64::from(tag));
        let mut occupied = inputs[variant].iter().copied().peekable();
        for (slot, &field) in fields.iter().enumerate() {
            if let Some((_, arg)) = occupied.next_if(|&(filled, _)| filled == slot) {
                if !self.values[&values[arg]].push_local(self.out, self.param_count) {
                    return Err("missing local for typed sum payload".into());
                }
            } else {
                default_value(self.out, self.relocations.as_deref_mut(), field);
            }
        }
        self.gc_index(STRUCT_NEW, heap);
        self.record_gc_alloc_const(16 + nfields * 8);
        Ok(())
    }

    fn struct_field(&mut self, opcode: u8, heap: usize, field: usize) {
        self.gc_index(opcode, heap);
        uleb(self.out, field);
    }

    fn array_operand(&mut self, base: ValueId, stride: Option<u32>, subscript: ValueId, elem: &Type, store: bool) -> Result<usize> {
        let value = self.value(base)?;
        let (ty, local) = if let Some(stride) = stride {
            let addr = value.array_ptr.unwrap();
            if addr.stride != stride {
                return Err("unchecked access uses a different stride than its data pointer".into());
            }
            (addr.sequence, self.value(addr.source)?.local)
        } else {
            (value.ty, value.local)
        };
        let local = local.expect("array operand has a Wasm local");
        if store && matches!(ty, Type::ReadSlice(_) | Type::FrozenBuffer(_)) {
            return Err("cannot mutate read-only slice or frozen buffer".into());
        }
        if let Some(actual) = slice_element_type(ty) {
            if actual != elem {
                return Err(format!("slice element has type {actual:?}; expected {elem:?}"));
            }
            self.expect(subscript, &USIZE)?;
            let view = self.types.view_repr(elem)?;
            if stride.is_none() {
                self.check_index(subscript, |this| {
                    this.view_field(local, view, VIEW_LENGTH);
                    Ok(())
                })?;
            }
            self.view_field(local, view, VIEW_OWNER);
            self.view_field(local, view, VIEW_START);
            self.get(subscript)?;
            self.out.extend([0xa7, 0x6a]); // index fits; offset + index is within the owner
        } else {
            let (actual, len) = array_element_type(ty).expect("validated array operand");
            if actual != elem {
                return Err(format!("array element has type {actual:?}; expected {elem:?}"));
            }
            if stride.is_none() {
                self.check_index(subscript, |this| {
                    if let Some(len) = len {
                        int_const(this.out, I32, len as i64);
                        Ok(())
                    } else {
                        this.array_len(base)
                    }
                })?;
            }
            index(self.out, GET, local);
            self.get(subscript)?;
            self.out.push(0xa7);
        }
        let WasmType::Ref(id) = self.types.array_repr(elem)? else { unreachable!() };
        Ok(id)
    }

    /// Compare all index bits before converting to Wasm's array index width.
    /// `length` emits an `i32` that is interpreted as unsigned.
    fn check_index(&mut self, subscript: ValueId, length: impl Fn(&mut Self) -> Result<()>) -> Result<()> {
        self.expect(subscript, &USIZE)?;
        self.get(subscript)?;
        length(self)?;
        self.out.push(0xad);
        self.int_cmp(I64, 0x4f); // ge_u
        self.raise_bounds_if(subscript, length)
    }

    fn view_field(&mut self, local: usize, view: usize, field: usize) {
        index(self.out, GET, local);
        self.gc_index(STRUCT_GET, view);
        uleb(self.out, field);
    }

    fn whole_view(&mut self, owner: ValueId, elem: &Type) -> Result<()> {
        let input = self.value(owner)?.ty;
        if slice_element_type(input) == Some(elem) {
            // Read-only projection of an existing mutable view.
            return self.get(owner);
        }
        if !matches!(input, Type::Buffer(actual) | Type::FrozenBuffer(actual) if actual.as_ref() == elem) {
            return Err("view operand must be a buffer of its declared element type".into());
        }
        self.get(owner)?;
        int_const(self.out, I32, 0);
        self.get(owner)?;
        self.out.extend([GC, ARRAY_LEN]);
        let view = self.types.view_repr(elem)?;
        self.gc_index(STRUCT_NEW, view);
        Ok(())
    }

    fn subview(&mut self, base: ValueId, start: ValueId, end: ValueId, ty: &Type) -> Result<()> {
        let elem = slice_element_type(ty).expect("validated subslice result");
        self.expect(base, ty)?;
        self.expect(start, &USIZE)?;
        self.expect(end, &USIZE)?;
        let local = self.value(base)?.local.expect("view has a Wasm local");
        let view = self.types.view_repr(elem)?;
        self.get(start)?;
        self.get(end)?;
        self.int_cmp(I64, 0x4b); // gt_u
        self.get(end)?;
        self.view_field(local, view, VIEW_LENGTH);
        self.out.push(0xad); // i64.extend_i32_u
        self.int_cmp(I64, 0x4b);
        self.out.push(0x72); // i32.or
        self.raise_bounds_if(end, |this| {
            this.view_field(local, view, VIEW_LENGTH);
            Ok(())
        })?;

        // start <= end <= length, so all results fit in the owner's u32 range.
        self.view_field(local, view, VIEW_OWNER);
        self.view_field(local, view, VIEW_START);
        self.get(start)?;
        self.out.extend([0xa7, 0x6a]); // start offset in owner
        self.get(end)?;
        self.out.push(0xa7);
        self.get(start)?;
        self.out.extend([0xa7, 0x6b]); // length = end - start
        self.gc_index(STRUCT_NEW, view);
        Ok(())
    }

    fn narrow_usize(&mut self, value: ValueId, exclusive_bound: u64) -> Result<()> {
        self.expect(value, &USIZE)?;
        self.get(value)?;
        int_const(self.out, I64, exclusive_bound as i64);
        self.int_cmp(I64, 0x4f); // ge_u
        self.trap_if();
        self.get(value)?;
        self.out.push(0xa7); // i32.wrap_i64
        Ok(())
    }

    fn array_load(&mut self, base: ValueId, stride: Option<u32>, index: ValueId, elem: &Type, result: &Type) -> Result<()> {
        if elem != result {
            return Err(format!("array load result has type {result:?}; expected {elem:?}"));
        }
        let id = self.array_operand(base, stride, index, elem, false)?;
        let opcode = match elem {
            Type::Int(IntWidth::I8 | IntWidth::I16) => ARRAY_GET_S,
            Type::Unit | Type::Int(IntWidth::U8 | IntWidth::U16) => ARRAY_GET_U,
            _ => ARRAY_GET,
        };
        self.gc_index(opcode, id);
        if *elem == Type::Unit {
            self.out.push(0x1a); // the packed placeholder has no SSA value
        }
        Ok(())
    }

    fn array_store(&mut self, base: ValueId, stride: Option<u32>, index: ValueId, value: ValueId, elem: &Type, result: &Type) -> Result<()> {
        if *result != Type::Unit {
            return Err("array store requires a Unit result".into());
        }
        let id = self.array_operand(base, stride, index, elem, true)?;
        if self.value(value)?.ty == &Type::Unit && *elem != Type::Unit {
            self.array_clear_value(elem)?;
        } else {
            self.array_element(value, elem)?;
        }
        self.gc_index(ARRAY_SET, id);
        Ok(())
    }

    fn array_element(&mut self, value: ValueId, elem: &Type) -> Result<()> {
        self.expect(value, elem)?;
        if *elem == Type::Unit {
            int_const(self.out, I32, 0);
        } else {
            self.get(value)?;
        }
        Ok(())
    }

    fn array_clear_value(&mut self, elem: &Type) -> Result<()> {
        let field = self.types.storage_field(elem)?.expect("non-Unit array field");
        default_value(self.out, self.relocations.as_deref_mut(), field);
        Ok(())
    }

    // A frozen buffer is a snapshot, not an alias. Native Wasm GC arrays keep
    // packed elements and their references; array.copy avoids a Flisp loop.
    // https://webassembly.github.io/spec/core/syntax/instructions.html
    fn freeze_buffer(&mut self, source: ValueId, result: ValueId, elem: &Type) -> Result<()> {
        let source_ty = self.value(source)?.ty;
        if !matches!(source_ty, Type::Buffer(actual) if actual.as_ref() == elem) {
            return Err("freeze-buffer operand must be a Buffer of the result element type".into());
        }
        let WasmType::Ref(id) = self.types.array_repr(elem)? else { unreachable!() };
        self.copy_array(source, result, id, None)
    }

    fn array_len(&mut self, array: ValueId) -> Result<()> {
        self.get(array)?;
        self.out.extend([GC, ARRAY_LEN]);
        Ok(())
    }

    fn copy_length(&mut self, array: ValueId, range: Option<(ValueId, ValueId)>) -> Result<()> {
        if let Some((start, end)) = range {
            self.get(end)?;
            self.out.push(0xa7); // i32.wrap_i64
            self.get(start)?;
            self.out.extend([0xa7, 0x6b]); // end - start
            Ok(())
        } else {
            self.array_len(array)
        }
    }

    fn copy_array(&mut self, array: ValueId, result: ValueId, heap: usize, range: Option<(ValueId, ValueId)>) -> Result<()> {
        let local = self.value(result)?.local.expect("array copy has a reference result local");
        self.copy_length(array, range)?;
        self.gc_index(ARRAY_NEW_DEFAULT, heap);
        index(self.out, 0x22, local); // local.tee
        int_const(self.out, I32, 0);
        self.get(array)?;
        if let Some((start, _)) = range {
            self.get(start)?;
            self.out.push(0xa7);
        } else {
            int_const(self.out, I32, 0);
        }
        self.copy_length(array, range)?;
        self.gc_index(ARRAY_COPY, heap);
        self.reloc_index(RelocKind::TypeUnsigned, heap);
        Ok(())
    }

    // UTF-8 code points have one leading byte and zero or more continuation
    // bytes (10xxxxxx). Scans need only an unsigned byte load and a mask:
    // https://www.rfc-editor.org/rfc/rfc3629#section-3
    fn continuation_byte(&mut self) {
        int_const(self.out, I32, 0xc0);
        self.out.push(0x71); // i32.and
        int_const(self.out, I32, 0x80);
        self.out.push(0x46); // i32.eq
    }

    fn string_slice(&mut self, text: ValueId, start: ValueId, end: ValueId, result: ValueId) -> Result<()> {
        self.expect(text, &Type::String)?;
        self.expect(start, &USIZE)?;
        self.expect(end, &USIZE)?;
        let heap = self.types.string_heap();
        self.get(start)?;
        self.get(end)?;
        self.int_cmp(I64, 0x4b); // gt_u
        self.get(end)?;
        self.array_len(text)?;
        self.out.push(0xad); // i64.extend_i32_u
        self.int_cmp(I64, 0x4b);
        self.out.push(0x72); // i32.or
        self.raise_bounds_if(end, |this| this.array_len(text))?;
        for bound in [start, end] {
            self.get(bound)?;
            self.array_len(text)?;
            self.out.push(0xad);
            self.int_cmp(I64, 0x49); // lt_u; EOF is itself a valid char boundary
            self.out.extend([0x04, EMPTY]); // if
            self.get(text)?;
            self.get(bound)?;
            self.out.push(0xa7);
            self.gc_index(ARRAY_GET_U, heap);
            self.continuation_byte();
            self.raise_bounds_if(bound, |this| this.array_len(text))?;
            self.out.push(END);
        }
        self.copy_array(text, result, heap, Some((start, end)))
    }

    fn string_char_count(&mut self, text: ValueId, result: ValueId) -> Result<()> {
        self.expect(text, &Type::String)?;
        let heap = self.types.string_heap();
        let cursor = self.text_index.expect("declared UTF-8 scan local");
        let counter = self.value(result)?.local.expect("character count has an i64 result local");
        self.array_len(text)?;
        index(self.out, SET, cursor);
        int_const(self.out, I64, 0);
        index(self.out, SET, counter);
        self.out.extend([0x02, EMPTY, 0x03, EMPTY]); // block + loop
        index(self.out, GET, cursor);
        self.out.extend([0x45, 0x0d, 1]); // finished
        index(self.out, GET, counter);
        self.get(text)?;
        index(self.out, GET, cursor);
        int_const(self.out, I32, 1);
        self.out.push(0x6b); // i32.sub
        index(self.out, 0x22, cursor);
        self.gc_index(ARRAY_GET_U, heap);
        self.continuation_byte();
        self.out.extend([0x45, 0xad, 0x7c]); // invert, i64.extend_i32_u, i64.add
        index(self.out, SET, counter);
        self.out.extend([0x0c, 0, END, END]);
        index(self.out, GET, counter);
        Ok(())
    }

    fn emit_platform_text_arg(&mut self, val: ValueId) -> Result<()> {
        let ty = self.value(val)?.ty;
        match ty {
            Type::String => self.get(val),
            Type::Buffer(e) | Type::FrozenBuffer(e) | Type::Array { elem: e, .. }
                if **e == Type::Int(IntWidth::U8) => self.get(val),
            Type::Bool => {
                let heap = self.types.string_heap();
                let t_global = self.globals.literal("true", self.types)?;
                let f_global = self.globals.literal("false", self.types)?;
                self.out.push(0x23);
                self.reloc_index(RelocKind::Global, t_global);
                self.out.push(REF_AS_NON_NULL);
                self.out.push(0x23);
                self.reloc_index(RelocKind::Global, f_global);
                self.out.push(REF_AS_NON_NULL);
                self.get(val)?;
                self.out.extend([0x1c, 1]);
                self.value_type(WasmType::Ref(heap), false);
                Ok(())
            }
            Type::Int(w) => {
                self.get(val)?;
                if int_repr(*w) == I32 {
                    self.out.push(0xac + u8::from(!w.is_signed()));
                }
                int_const(self.out, I32, i64::from(w.is_signed()));
                let formatter = self.funcs.decimal(self.types);
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, formatter);
                Ok(())
            }
            Type::BigInt => {
                self.get(val)?;
                let rt = self.funcs.bigint(self.types, self.globals)?;
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, rt.to_string);
                Ok(())
            }
            _ => Err(format!("unsupported platform text argument type {ty:?}")),
        }
    }

    fn push_empty_bytes(&mut self) -> Result<()> {
        let g = self.globals.literal("", self.types)?;
        self.out.push(0x23);
        self.reloc_index(RelocKind::Global, g);
        self.out.push(REF_AS_NON_NULL);
        Ok(())
    }

    fn emit_platform_intrinsic(&mut self, op: Intrinsic, args: &[ValueId], ty: &Type) -> Result<()> {
        use Intrinsic::*;
        let arity_ok = match op {
            ArgsGet | ProcessExit | SleepMs | TcpAccept | HandleClose | FileRead | FileReadBytes
            | EnvGet | EnvHas | Print | Println | Eprint | Eprintln | FileExists | FileDelete
            | FileSize | DirCreate | DirList | IsDir | IsFile | ProcRun | TcpListen
            | TcpConnect | NativeJitCompile | NativeThreadCancel | WasmIsoJoin | WasmIsoResult | WasmChanNew
            | WasmChanRecv | WasmChanClose | WasmHostRet => args.len() == 1,
            TcpRead | TcpWrite | ResolveRegularFile | FileWrite | FileWriteBytes | FileAppend
            | EnvSet | WasmIsoSpawn | WasmChanSend | WasmHostCall => args.len() == 2,
            PublishArtifact => args.len() == 2 || args.len() == 3,
            _ => args.is_empty(),
        };
        if !arity_ok {
            return Err(format!("unsupported intrinsic {op:?} with {} operands and result type {ty:?}", args.len()));
        }
        let code = platform_op_code(op).expect("checked platform op");
        let exchange_fn = self.funcs.platform_exchange(self.types);
        let reply_fn = self.funcs.platform_reply(self.types);
        let status = self.platform_status.expect("platform status local");

        int_const(self.out, I32, i64::from(code));
        match op {
            ArgsGet | ProcessExit | SleepMs | TcpAccept | HandleClose | NativeThreadCancel | WasmIsoJoin
            | WasmChanNew | WasmChanRecv | WasmChanClose => {
                if let Some(&a0) = args.first() {
                    self.get(a0)?;
                    if let Type::Int(w) = *self.value(a0)?.ty {
                        if int_repr(w) == I32 {
                            self.out.push(0xac + u8::from(!w.is_signed()));
                        }
                    }
                } else {
                    int_const(self.out, I64, 0);
                }
                self.push_empty_bytes()?;
                self.push_empty_bytes()?;
            }
            TcpRead => {
                // Pack (stream_id << 32) | (max_bytes & 0xFFFFFFFF) into scalar.
                self.get(args[0])?;
                int_const(self.out, I64, 32);
                self.out.push(0x86); // i64.shl
                self.get(args[1])?;
                if let Type::Int(w) = *self.value(args[1])?.ty {
                    if int_repr(w) == I32 {
                        self.out.push(0xad); // i64.extend_i32_u
                    }
                }
                int_const(self.out, I64, 0xffff_ffff);
                self.out.push(0x83); // i64.and
                self.out.push(0x84); // i64.or
                self.push_empty_bytes()?;
                self.push_empty_bytes()?;
            }
            TcpWrite | WasmIsoSpawn | WasmChanSend | WasmHostCall => {
                self.get(args[0])?;
                self.emit_platform_text_arg(args[1])?;
                self.push_empty_bytes()?;
            }
            PublishArtifact => {
                // (publish-artifact! path bytes executable)
                if let Some(&exec) = args.get(2) {
                    self.get(exec)?;
                    self.out.push(0xad); // i64.extend_i32_u
                } else {
                    int_const(self.out, I64, 0);
                }
                self.emit_platform_text_arg(args[0])?;
                self.emit_platform_text_arg(args[1])?;
            }
            ResolveRegularFile | FileWrite | FileWriteBytes | FileAppend | EnvSet => {
                int_const(self.out, I64, 0);
                self.emit_platform_text_arg(args[0])?;
                self.emit_platform_text_arg(args[1])?;
            }
            FileRead | FileReadBytes | EnvGet | EnvHas | Print | Println | Eprint | Eprintln
            | FileExists | FileDelete | FileSize | DirCreate | DirList | IsDir | IsFile | ProcRun
            | TcpListen | TcpConnect | NativeJitCompile | WasmIsoResult | WasmHostRet => {
                int_const(self.out, I64, 0);
                self.emit_platform_text_arg(args[0])?;
                self.push_empty_bytes()?;
            }
            _ => {
                int_const(self.out, I64, 0);
                self.push_empty_bytes()?;
                self.push_empty_bytes()?;
            }
        }
        self.out.push(CALL);
        self.reloc_index(RelocKind::Function, exchange_fn);
        index(self.out, SET, status);

        if *ty == Type::Never {
            self.out.push(UNREACHABLE);
            return Ok(());
        }
        // Negative status encodes `~error_len` for fallible ops; infallible U64 ops (EntropyU64,
        // clocks) can legitimately have bit 63 set!
        if !matches!(op, EntropyU64 | ClockMonotonicNs | ClockWallNs) {
            index(self.out, GET, status);
            int_const(self.out, I64, 0);
            self.out.push(0x53); // i64.lt_s
            self.raise_string_if(|this| {
                index(this.out, GET, status);
                int_const(this.out, I64, -1);
                this.out.push(0x85); // i64.xor (~status)
                this.out.push(CALL);
                this.reloc_index(RelocKind::Function, reply_fn);
                Ok(())
            })?;
        }
        match ty {
            Type::Unit => {}
            Type::Bool => {
                index(self.out, GET, status);
                self.out.push(0xa7); // i32.wrap_i64
            }
            Type::Int(w) if op == NativeJitCompile && *w == IntWidth::I64 => {
                // `case 40` writes the 8-byte little-endian signed i64 result into linear memory[0..8].
                self.out.extend([0x41, 0x00, 0x29, 0x00, 0x00]); // i32.const 0; i64.load align=0 offset=0
            }
            Type::Int(w) => {
                index(self.out, GET, status);
                if int_repr(*w) == I32 {
                    self.out.push(0xa7);
                    self.normalize(*w);
                }
            }
            Type::Handle(_) => {
                index(self.out, GET, status);
            }
            Type::String => {
                index(self.out, GET, status);
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, reply_fn);
            }
            Type::Buffer(e) if **e == Type::Int(IntWidth::U8) => {
                index(self.out, GET, status);
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, reply_fn);
            }
            Type::Buffer(e) if **e == Type::String => {
                let dir_reply_fn = self.funcs.platform_dir_reply(self.types)?;
                index(self.out, GET, status);
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, dir_reply_fn);
            }
            _ => return Err(format!("unsupported platform return type {ty:?}")),
        }
        Ok(())
    }

    fn string_trim(&mut self, text: ValueId, result: ValueId) -> Result<()> {
        self.expect(text, &Type::String)?;
        let heap = self.types.string_heap();
        let dst = self.value(result)?.local.expect("trim result local");
        let start = self.text_index.expect("scratch locals");
        let end = start + 1;
        let ch = start + 2;
        int_const(self.out, I32, 0);
        index(self.out, SET, start);
        self.array_len(text)?;
        index(self.out, SET, end);
        // Advance start past ASCII whitespace (0x09..=0x0D, 0x20)
        self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
        index(self.out, GET, start);
        index(self.out, GET, end);
        self.out.extend([0x4f, 0x0d, 1]); // start >= end -> break
        self.get(text)?;
        index(self.out, GET, start);
        self.gc_index(ARRAY_GET_U, heap);
        index(self.out, 0x22, ch);
        int_const(self.out, I32, 32);
        self.out.push(0x46); // == ' '
        index(self.out, GET, ch);
        int_const(self.out, I32, 9);
        self.out.push(0x6b); // ch - 9
        int_const(self.out, I32, 4);
        self.out.extend([0x4d, 0x72, 0x45, 0x0d, 1]); // (u32)(ch - 9) <= 4 | or | eqz -> break
        index(self.out, GET, start);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, SET, start);
        self.out.extend([0x0c, 0, END, END]);
        // Retreat end past ASCII whitespace
        self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
        index(self.out, GET, end);
        index(self.out, GET, start);
        self.out.extend([0x4d, 0x0d, 1]); // end <= start -> break
        self.get(text)?;
        index(self.out, GET, end);
        int_const(self.out, I32, 1);
        self.out.push(0x6b);
        self.gc_index(ARRAY_GET_U, heap);
        index(self.out, 0x22, ch);
        int_const(self.out, I32, 32);
        self.out.push(0x46);
        index(self.out, GET, ch);
        int_const(self.out, I32, 9);
        self.out.push(0x6b);
        int_const(self.out, I32, 4);
        self.out.extend([0x4d, 0x72, 0x45, 0x0d, 1]);
        index(self.out, GET, end);
        int_const(self.out, I32, 1);
        self.out.push(0x6b);
        index(self.out, SET, end);
        self.out.extend([0x0c, 0, END, END]);
        // Copy [start..end] into fresh string
        index(self.out, GET, end);
        index(self.out, GET, start);
        self.out.push(0x6b);
        index(self.out, 0x22, ch);
        self.gc_index(ARRAY_NEW_DEFAULT, heap);
        index(self.out, SET, dst);
        index(self.out, GET, dst);
        int_const(self.out, I32, 0);
        self.get(text)?;
        index(self.out, GET, start);
        index(self.out, GET, ch);
        self.gc_index(ARRAY_COPY, heap);
        self.reloc_index(RelocKind::TypeUnsigned, heap);
        Ok(())
    }

    fn string_index_of(&mut self, hay: ValueId, needle: ValueId, as_bool: bool) -> Result<()> {
        self.expect(hay, &Type::String)?;
        self.expect(needle, &Type::String)?;
        let helper = self.funcs.two_way_search(self.types);
        self.get(hay)?;
        self.get(needle)?;
        self.out.push(CALL);
        self.reloc_index(RelocKind::Function, helper);
        if as_bool {
            int_const(self.out, I64, 0);
            self.out.push(0x59); // i64.ge_s (index >= 0 -> found)
        }
        Ok(())
    }

    fn string_parse_i64(&mut self, text: ValueId, result: ValueId) -> Result<()> {
        self.expect(text, &Type::String)?;
        let heap = self.types.string_heap();
        let acc = self.value(result)?.local.expect("parse_i64 result local");
        let i = self.text_index.expect("scratch locals");
        let n = i + 1;
        let neg = i + 2;
        self.array_len(text)?;
        index(self.out, 0x22, n);
        self.out.push(0x45); // empty string
        self.raise_text_if("ArithmeticError: invalid integer")?;
        int_const(self.out, I32, 0);
        index(self.out, SET, i);
        int_const(self.out, I32, 0);
        index(self.out, SET, neg);
        // Optional leading '-'
        self.get(text)?;
        int_const(self.out, I32, 0);
        self.gc_index(ARRAY_GET_U, heap);
        int_const(self.out, I32, i64::from(b'-'));
        self.out.extend([0x46, 0x04, EMPTY]);
        int_const(self.out, I32, 1);
        index(self.out, SET, neg);
        int_const(self.out, I32, 1);
        index(self.out, SET, i);
        index(self.out, GET, n);
        int_const(self.out, I32, 1);
        self.out.push(0x46); // just "-"
        self.raise_text_if("ArithmeticError: invalid integer")?;
        self.out.push(END);
        // Accumulate negative magnitude in `acc` with exact signed i64::MIN / i64::MAX overflow detection!
        int_const(self.out, I64, 0);
        index(self.out, SET, acc);
        self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
        index(self.out, GET, i);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 1]); // i >= n -> break
        // digit = byte - '0'; reject if > 9 unsigned
        self.get(text)?;
        index(self.out, GET, i);
        self.gc_index(ARRAY_GET_U, heap);
        int_const(self.out, I32, i64::from(b'0'));
        self.out.push(0x6b);
        int_const(self.out, I32, 9);
        self.out.push(0x4b); // >_u 9
        self.raise_text_if("ArithmeticError: invalid integer")?;
        // Overflow check: acc < -922337203685477580 || (acc == -922337203685477580 && digit > (neg ? 8 : 7))
        index(self.out, GET, acc);
        int_const(self.out, I64, i64::MIN / 10);
        self.out.push(0x53); // i64.lt_s
        index(self.out, GET, acc);
        int_const(self.out, I64, i64::MIN / 10);
        self.out.push(0x51); // i64.eq
        self.get(text)?;
        index(self.out, GET, i);
        self.gc_index(ARRAY_GET_U, heap);
        int_const(self.out, I32, i64::from(b'0'));
        self.out.push(0x6b); // digit
        int_const(self.out, I32, 7);
        index(self.out, GET, neg);
        self.out.push(0x6a); // 7 + neg (7 for positive, 8 for negative)
        self.out.push(0x4b); // i32.gt_u
        self.out.push(0x71); // i32.and
        self.out.push(0x72); // i32.or
        self.raise_text_if("ArithmeticError: integer overflow")?;
        // acc = acc * 10 - digit
        index(self.out, GET, acc);
        int_const(self.out, I64, 10);
        self.out.push(0x7e); // i64.mul
        self.get(text)?;
        index(self.out, GET, i);
        self.gc_index(ARRAY_GET_U, heap);
        int_const(self.out, I32, i64::from(b'0'));
        self.out.extend([0x6b, 0xad, 0x7d]); // sub '0', extend_u, i64.sub
        index(self.out, SET, acc);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 0, END, END]);
        // If not negative, negate acc (exact since overflow already checked)
        index(self.out, GET, neg);
        self.out.extend([0x04, I64]);
        index(self.out, GET, acc);
        self.out.push(0x05);
        int_const(self.out, I64, 0);
        index(self.out, GET, acc);
        self.out.push(0x7d);
        self.out.push(END);
        Ok(())
    }

    fn string_from_bytes(&mut self, source: ValueId, result: ValueId) -> Result<()> {
        let heap = self.types.string_heap();
        let src_ty = self.value(source)?.ty;
        match src_ty {
            Type::Buffer(e) | Type::FrozenBuffer(e) if **e == Type::Int(IntWidth::U8) => {
                self.copy_array(source, result, heap, None)?;
            }
            Type::Slice(e) | Type::ReadSlice(e) if **e == Type::Int(IntWidth::U8) => {
                let view = self.types.view_repr(e)?;
                let src_local = self.value(source)?.local.expect("view local");
                let dst_local = self.value(result)?.local.expect("string result local");
                self.view_field(src_local, view, VIEW_LENGTH);
                self.gc_index(ARRAY_NEW_DEFAULT, heap);
                index(self.out, SET, dst_local);
                index(self.out, GET, dst_local);
                int_const(self.out, I32, 0);
                self.view_field(src_local, view, VIEW_OWNER);
                self.view_field(src_local, view, VIEW_START);
                self.view_field(src_local, view, VIEW_LENGTH);
                self.gc_index(ARRAY_COPY, heap);
                self.reloc_index(RelocKind::TypeUnsigned, heap);
            }
            _ => return Err(format!("bytes->string expects U8 Buffer/Slice, found {src_ty:?}")),
        }
        // Strict RFC 3629 UTF-8 validation on copied string bytes before returning!
        let dst_local = self.value(result)?.local.expect("string result local");
        let i = self.text_index.expect("scratch locals");
        let n = i + 1;
        let b = i + 2;
        index(self.out, GET, dst_local);
        self.out.extend([GC, ARRAY_LEN]);
        index(self.out, SET, n);
        int_const(self.out, I32, 0);
        index(self.out, SET, i);
        // Validate loop; returns 0 if valid UTF-8, 1 on any violation.
        self.out.extend([0x02, I32]); // block $done (result i32)
        self.out.extend([0x02, EMPTY]); // block $bad_utf8
        self.out.extend([0x02, EMPTY, 0x03, EMPTY]); // block $ok; loop $lp
        index(self.out, GET, i);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 1]); // i >= n -> br $ok
        index(self.out, GET, dst_local);
        index(self.out, GET, i);
        self.gc_index(ARRAY_GET_U, heap);
        index(self.out, 0x22, b);
        int_const(self.out, I32, 0x80);
        self.out.extend([0x49, 0x04, EMPTY]); // ASCII < 0x80
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 1]); // continue $lp (depth: if=0, loop=1)
        self.out.push(0x05); // else non-ASCII
        // 2-byte: 0xC2..=0xDF + [0x80..=0xBF]
        index(self.out, GET, b);
        int_const(self.out, I32, 0xC2);
        self.out.push(0x6b);
        int_const(self.out, I32, 0xDF - 0xC2);
        self.out.extend([0x4d, 0x04, EMPTY]); // le_u -> 2-byte
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 4]); // i+1 >= n -> br $bad_utf8 (if2=0, if1=1, lp=2, ok=3, bad=4)
        index(self.out, GET, dst_local);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 4]); // !cont -> br $bad_utf8
        index(self.out, GET, i);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 2]); // continue $lp
        self.out.push(0x05); // else check 3-byte
        // 3-byte: 0xE0..=0xEF
        index(self.out, GET, b);
        int_const(self.out, I32, 0xE0);
        self.out.push(0x6b);
        int_const(self.out, I32, 0xEF - 0xE0);
        self.out.extend([0x4d, 0x04, EMPTY]); // le_u -> 3-byte
        index(self.out, GET, i);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 5]); // i+2 >= n -> br $bad_utf8
        // Check byte1: E0 requires A0..BF, ED requires 80..9F, others require 80..BF
        index(self.out, GET, dst_local);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 5]);
        // E0 overlong check: b == 0xE0 && b1 < 0xA0
        index(self.out, GET, b);
        int_const(self.out, I32, 0xE0);
        self.out.push(0x46);
        index(self.out, GET, dst_local);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        int_const(self.out, I32, 0xA0);
        self.out.extend([0x49, 0x71, 0x0d, 5]);
        // ED surrogate check: b == 0xED && b1 >= 0xA0
        index(self.out, GET, b);
        int_const(self.out, I32, 0xED);
        self.out.push(0x46);
        index(self.out, GET, dst_local);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        int_const(self.out, I32, 0xA0);
        self.out.extend([0x4f, 0x71, 0x0d, 5]);
        // Check byte2 continuation
        index(self.out, GET, dst_local);
        index(self.out, GET, i);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 5]);
        index(self.out, GET, i);
        int_const(self.out, I32, 3);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 3]); // continue $lp
        self.out.push(0x05); // else check 4-byte: 0xF0..=0xF4
        index(self.out, GET, b);
        int_const(self.out, I32, 0xF0);
        self.out.push(0x6b);
        int_const(self.out, I32, 0xF4 - 0xF0);
        self.out.extend([0x4b, 0x0d, 5]); // gt_u -> invalid lead byte -> br $bad_utf8
        index(self.out, GET, i);
        int_const(self.out, I32, 3);
        self.out.push(0x6a);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 5]); // i+3 >= n -> br $bad_utf8
        // byte1 continuation + F0 overlong (< 0x90) + F4 > U+10FFFF (>= 0x90)
        index(self.out, GET, dst_local);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 5]);
        index(self.out, GET, b);
        int_const(self.out, I32, 0xF0);
        self.out.push(0x46);
        index(self.out, GET, dst_local);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        int_const(self.out, I32, 0x90);
        self.out.extend([0x49, 0x71, 0x0d, 5]);
        index(self.out, GET, b);
        int_const(self.out, I32, 0xF4);
        self.out.push(0x46);
        index(self.out, GET, dst_local);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        int_const(self.out, I32, 0x90);
        self.out.extend([0x4f, 0x71, 0x0d, 5]);
        // byte2 & byte3 continuation
        for off in [2i64, 3] {
            index(self.out, GET, dst_local);
            index(self.out, GET, i);
            int_const(self.out, I32, off);
            self.out.push(0x6a);
            self.gc_index(ARRAY_GET_U, heap);
            self.continuation_byte();
            self.out.extend([0x45, 0x0d, 5]);
        }
        index(self.out, GET, i);
        int_const(self.out, I32, 4);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 3]); // continue $lp
        self.out.extend([END, END, END]); // end 3-byte if, 2-byte if, ASCII if
        self.out.extend([END, END]); // end $lp, $ok
        int_const(self.out, I32, 0); // valid UTF-8
        self.out.extend([0x0c, 1, END]); // br $done, end $bad_utf8
        int_const(self.out, I32, 1); // invalid UTF-8
        self.out.push(END); // end $done
        // Lossy WHATWG maximal-subpart U+FFFD replacement when invalid UTF-8 was found
        // (preserves non-raising `! (Read Alloc)` contract and matches hosted `Utf8Chunks`).
        self.out.extend([0x04, EMPTY]); // if (invalid != 0)
        let src_arr = self.str_tmp.expect("str_tmp local for StrFromBytes");
        let b1 = i + 3;
        let out_idx = i + 4;
        index(self.out, GET, dst_local);
        index(self.out, SET, src_arr);
        // Pass 1: measure exact output byte length into `out_idx`.
        self.emit_utf8_lossy_pass(heap, src_arr, None, i, n, b, b1, out_idx);
        // Allocate new string array of length `out_idx`.
        index(self.out, GET, out_idx);
        self.gc_index(ARRAY_NEW_DEFAULT, heap);
        index(self.out, SET, dst_local);
        // Pass 2: decode valid sequences and write U+FFFD (EF BF BD) per maximal ill-formed subpart.
        self.emit_utf8_lossy_pass(heap, src_arr, Some(dst_local), i, n, b, b1, out_idx);
        self.out.push(END); // end if (invalid != 0)
        if let Some(g) = self.globals.gc_live_bytes {
            self.out.push(0x23);
            self.reloc_index(RelocKind::Global, g);
            index(self.out, GET, dst_local);
            self.out.extend([GC, ARRAY_LEN, 0xad]); // array.len; i64.extend_i32_u
            int_const(self.out, I64, 16);
            self.out.push(0x7c);
            self.out.push(0x7c);
            self.out.push(0x24);
            self.reloc_index(RelocKind::Global, g);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_utf8_lossy_pass(
        &mut self,
        heap: usize,
        src_arr: usize,
        dst_arr: Option<usize>,
        i: usize,
        n: usize,
        b: usize,
        b1: usize,
        out_idx: usize,
    ) {
        int_const(self.out, I32, 0);
        index(self.out, SET, i);
        int_const(self.out, I32, 0);
        index(self.out, SET, out_idx);
        // block $done; loop $lp
        self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
        index(self.out, GET, i);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 1]); // i >= n -> br $done
        index(self.out, GET, src_arr);
        index(self.out, GET, i);
        self.gc_index(ARRAY_GET_U, heap);
        index(self.out, 0x22, b);
        int_const(self.out, I32, 0x80);
        self.out.extend([0x49, 0x04, EMPTY]); // if b < 0x80 (ASCII)
        if let Some(dst) = dst_arr {
            index(self.out, GET, dst);
            index(self.out, GET, out_idx);
            index(self.out, GET, b);
            self.gc_index(ARRAY_SET, heap);
        }
        index(self.out, GET, out_idx);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, SET, out_idx);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 1]); // br $lp
        self.out.push(END); // end ASCII if

        // block $emit_fffd; block $bad3; block $bad2; block $bad1
        self.out.extend([0x02, EMPTY, 0x02, EMPTY, 0x02, EMPTY, 0x02, EMPTY]);

        // 2-byte: 0xC2..=0xDF
        index(self.out, GET, b);
        int_const(self.out, I32, 0xC2);
        self.out.push(0x6b);
        int_const(self.out, I32, 0xDF - 0xC2);
        self.out.extend([0x4d, 0x04, EMPTY]); // if 2-byte (depths: if=0, bad1=1, bad2=2, bad3=3, fffd=4, lp=5)
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 1]); // br $bad1
        index(self.out, GET, src_arr);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        index(self.out, 0x22, b1);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 1]); // br $bad1
        if let Some(dst) = dst_arr {
            index(self.out, GET, dst);
            index(self.out, GET, out_idx);
            index(self.out, GET, b);
            self.gc_index(ARRAY_SET, heap);
            index(self.out, GET, dst);
            index(self.out, GET, out_idx);
            int_const(self.out, I32, 1);
            self.out.push(0x6a);
            index(self.out, GET, b1);
            self.gc_index(ARRAY_SET, heap);
        }
        index(self.out, GET, out_idx);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        index(self.out, SET, out_idx);
        index(self.out, GET, i);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 5]); // br $lp
        self.out.push(END);

        // 3-byte: 0xE0..=0xEF
        index(self.out, GET, b);
        int_const(self.out, I32, 0xE0);
        self.out.push(0x6b);
        int_const(self.out, I32, 0xEF - 0xE0);
        self.out.extend([0x4d, 0x04, EMPTY]);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 1]); // br $bad1
        index(self.out, GET, src_arr);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        index(self.out, 0x22, b1);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 1]); // br $bad1
        index(self.out, GET, b);
        int_const(self.out, I32, 0xE0);
        self.out.push(0x46);
        index(self.out, GET, b1);
        int_const(self.out, I32, 0xA0);
        self.out.extend([0x49, 0x71, 0x0d, 1]); // br $bad1
        index(self.out, GET, b);
        int_const(self.out, I32, 0xED);
        self.out.push(0x46);
        index(self.out, GET, b1);
        int_const(self.out, I32, 0xA0);
        self.out.extend([0x4f, 0x71, 0x0d, 1]); // br $bad1
        index(self.out, GET, i);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 2]); // br $bad2
        index(self.out, GET, src_arr);
        index(self.out, GET, i);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 2]); // br $bad2
        if let Some(dst) = dst_arr {
            for off in 0..3i64 {
                index(self.out, GET, dst);
                index(self.out, GET, out_idx);
                if off > 0 {
                    int_const(self.out, I32, off);
                    self.out.push(0x6a);
                }
                index(self.out, GET, src_arr);
                index(self.out, GET, i);
                if off > 0 {
                    int_const(self.out, I32, off);
                    self.out.push(0x6a);
                }
                self.gc_index(ARRAY_GET_U, heap);
                self.gc_index(ARRAY_SET, heap);
            }
        }
        index(self.out, GET, out_idx);
        int_const(self.out, I32, 3);
        self.out.push(0x6a);
        index(self.out, SET, out_idx);
        index(self.out, GET, i);
        int_const(self.out, I32, 3);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 5]); // br $lp
        self.out.push(END);

        // 4-byte: 0xF0..=0xF4
        index(self.out, GET, b);
        int_const(self.out, I32, 0xF0);
        self.out.push(0x6b);
        int_const(self.out, I32, 0xF4 - 0xF0);
        self.out.extend([0x4d, 0x04, EMPTY]);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 1]); // br $bad1
        index(self.out, GET, src_arr);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        index(self.out, 0x22, b1);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 1]); // br $bad1
        index(self.out, GET, b);
        int_const(self.out, I32, 0xF0);
        self.out.push(0x46);
        index(self.out, GET, b1);
        int_const(self.out, I32, 0x90);
        self.out.extend([0x49, 0x71, 0x0d, 1]); // br $bad1
        index(self.out, GET, b);
        int_const(self.out, I32, 0xF4);
        self.out.push(0x46);
        index(self.out, GET, b1);
        int_const(self.out, I32, 0x90);
        self.out.extend([0x4f, 0x71, 0x0d, 1]); // br $bad1
        index(self.out, GET, i);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 2]); // br $bad2
        index(self.out, GET, src_arr);
        index(self.out, GET, i);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 2]); // br $bad2
        index(self.out, GET, i);
        int_const(self.out, I32, 3);
        self.out.push(0x6a);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 3]); // br $bad3
        index(self.out, GET, src_arr);
        index(self.out, GET, i);
        int_const(self.out, I32, 3);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        self.continuation_byte();
        self.out.extend([0x45, 0x0d, 3]); // br $bad3
        if let Some(dst) = dst_arr {
            for off in 0..4i64 {
                index(self.out, GET, dst);
                index(self.out, GET, out_idx);
                if off > 0 {
                    int_const(self.out, I32, off);
                    self.out.push(0x6a);
                }
                index(self.out, GET, src_arr);
                index(self.out, GET, i);
                if off > 0 {
                    int_const(self.out, I32, off);
                    self.out.push(0x6a);
                }
                self.gc_index(ARRAY_GET_U, heap);
                self.gc_index(ARRAY_SET, heap);
            }
        }
        index(self.out, GET, out_idx);
        int_const(self.out, I32, 4);
        self.out.push(0x6a);
        index(self.out, SET, out_idx);
        index(self.out, GET, i);
        int_const(self.out, I32, 4);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 5]); // br $lp
        self.out.push(END);

        // end $bad1: advance 1, br $emit_fffd (depth 2)
        self.out.push(END);
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 2]);
        // end $bad2: advance 2, br $emit_fffd (depth 1)
        self.out.push(END);
        index(self.out, GET, i);
        int_const(self.out, I32, 2);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 1]);
        // end $bad3: advance 3, fallthrough to $emit_fffd
        self.out.push(END);
        index(self.out, GET, i);
        int_const(self.out, I32, 3);
        self.out.push(0x6a);
        index(self.out, SET, i);
        // end $emit_fffd: emit EF BF BD
        self.out.push(END);
        if let Some(dst) = dst_arr {
            for (off, byte) in [(0i64, 0xEF), (1, 0xBF), (2, 0xBD)] {
                index(self.out, GET, dst);
                index(self.out, GET, out_idx);
                if off > 0 {
                    int_const(self.out, I32, off);
                    self.out.push(0x6a);
                }
                int_const(self.out, I32, byte);
                self.gc_index(ARRAY_SET, heap);
            }
        }
        index(self.out, GET, out_idx);
        int_const(self.out, I32, 3);
        self.out.push(0x6a);
        index(self.out, SET, out_idx);
        self.out.extend([0x0c, 0]); // br $lp
        self.out.extend([END, END]); // end $lp, $done
    }

    fn string_from_char(&mut self, ch: ValueId, result: ValueId) -> Result<()> {
        self.expect(ch, &Type::Char)?;
        let heap = self.types.string_heap();
        let dst = self.value(result)?.local.expect("char->string result local");
        let len_l = self.text_index.expect("scratch locals");
        // Encode Unicode scalar into 1..=4 UTF-8 bytes directly in packed array.
        self.get(ch)?;
        int_const(self.out, I32, 0x80);
        self.out.extend([0x49, 0x04, EMPTY]); // i32.lt_u; if
        int_const(self.out, I32, 1);
        self.gc_index(ARRAY_NEW_DEFAULT, heap);
        index(self.out, SET, dst);
        index(self.out, GET, dst);
        int_const(self.out, I32, 0);
        self.get(ch)?;
        self.gc_index(ARRAY_SET, heap);
        self.out.push(0x05); // else
        self.get(ch)?;
        int_const(self.out, I32, 0x800);
        self.out.extend([0x49, 0x04, EMPTY]); // 2-byte UTF-8
        int_const(self.out, I32, 2);
        self.gc_index(ARRAY_NEW_DEFAULT, heap);
        index(self.out, SET, dst);
        index(self.out, GET, dst);
        int_const(self.out, I32, 0);
        int_const(self.out, I32, 0xC0);
        self.get(ch)?;
        int_const(self.out, I32, 6);
        self.out.extend([0x76, 0x72]); // shr_u, or
        self.gc_index(ARRAY_SET, heap);
        index(self.out, GET, dst);
        int_const(self.out, I32, 1);
        int_const(self.out, I32, 0x80);
        self.get(ch)?;
        int_const(self.out, I32, 0x3F);
        self.out.extend([0x71, 0x72]); // and, or
        self.gc_index(ARRAY_SET, heap);
        self.out.push(0x05); // else
        self.get(ch)?;
        int_const(self.out, I32, 0x10000);
        self.out.extend([0x49, 0x04, EMPTY]); // 3-byte UTF-8
        int_const(self.out, I32, 3);
        self.gc_index(ARRAY_NEW_DEFAULT, heap);
        index(self.out, SET, dst);
        index(self.out, GET, dst);
        int_const(self.out, I32, 0);
        int_const(self.out, I32, 0xE0);
        self.get(ch)?;
        int_const(self.out, I32, 12);
        self.out.extend([0x76, 0x72]);
        self.gc_index(ARRAY_SET, heap);
        index(self.out, GET, dst);
        int_const(self.out, I32, 1);
        int_const(self.out, I32, 0x80);
        self.get(ch)?;
        int_const(self.out, I32, 6);
        self.out.push(0x76);
        int_const(self.out, I32, 0x3F);
        self.out.extend([0x71, 0x72]);
        self.gc_index(ARRAY_SET, heap);
        index(self.out, GET, dst);
        int_const(self.out, I32, 2);
        int_const(self.out, I32, 0x80);
        self.get(ch)?;
        int_const(self.out, I32, 0x3F);
        self.out.extend([0x71, 0x72]);
        self.gc_index(ARRAY_SET, heap);
        self.out.push(0x05); // else 4-byte UTF-8
        int_const(self.out, I32, 4);
        self.gc_index(ARRAY_NEW_DEFAULT, heap);
        index(self.out, SET, dst);
        index(self.out, GET, dst);
        int_const(self.out, I32, 0);
        int_const(self.out, I32, 0xF0);
        self.get(ch)?;
        int_const(self.out, I32, 18);
        self.out.extend([0x76, 0x72]);
        self.gc_index(ARRAY_SET, heap);
        index(self.out, GET, dst);
        int_const(self.out, I32, 1);
        int_const(self.out, I32, 0x80);
        self.get(ch)?;
        int_const(self.out, I32, 12);
        self.out.push(0x76);
        int_const(self.out, I32, 0x3F);
        self.out.extend([0x71, 0x72]);
        self.gc_index(ARRAY_SET, heap);
        index(self.out, GET, dst);
        int_const(self.out, I32, 2);
        int_const(self.out, I32, 0x80);
        self.get(ch)?;
        int_const(self.out, I32, 6);
        self.out.push(0x76);
        int_const(self.out, I32, 0x3F);
        self.out.extend([0x71, 0x72]);
        self.gc_index(ARRAY_SET, heap);
        index(self.out, GET, dst);
        int_const(self.out, I32, 3);
        int_const(self.out, I32, 0x80);
        self.get(ch)?;
        int_const(self.out, I32, 0x3F);
        self.out.extend([0x71, 0x72]);
        self.gc_index(ARRAY_SET, heap);
        self.out.extend([END, END, END]);
        let _ = len_l;
        Ok(())
    }

    fn string_less(&mut self, left: ValueId, right: ValueId) -> Result<()> {
        self.expect(left, &Type::String)?;
        self.expect(right, &Type::String)?;
        let heap = self.types.string_heap();
        let i = self.text_index.expect("scratch locals");
        let min_len = i + 1;
        let bl = i + 2;
        self.array_len(left)?;
        index(self.out, SET, min_len);
        self.array_len(right)?;
        index(self.out, GET, min_len);
        self.out.extend([0x49, 0x04, EMPTY]); // right_len < left_len
        self.array_len(right)?;
        index(self.out, SET, min_len);
        self.out.push(END);
        int_const(self.out, I32, 0);
        index(self.out, SET, i);
        self.out.extend([0x02, I32, 0x03, EMPTY]); // block (result i32) { loop {
        index(self.out, GET, i);
        index(self.out, GET, min_len);
        self.out.extend([0x4f, 0x04, EMPTY]); // i >= min_len
        self.array_len(left)?;
        self.array_len(right)?;
        self.out.extend([0x49, 0x0c, 2, END]); // br block (left_len < right_len)
        self.get(left)?;
        index(self.out, GET, i);
        self.gc_index(ARRAY_GET_U, heap);
        index(self.out, 0x22, bl);
        self.get(right)?;
        index(self.out, GET, i);
        self.gc_index(ARRAY_GET_U, heap);
        self.out.extend([0x47, 0x04, EMPTY]); // bl != br
        index(self.out, GET, bl);
        self.get(right)?;
        index(self.out, GET, i);
        self.gc_index(ARRAY_GET_U, heap);
        self.out.extend([0x49, 0x0c, 2, END]); // br block (bl < br)
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 0, END, UNREACHABLE, END]);
        Ok(())
    }

    fn string_affix(&mut self, text: ValueId, affix: ValueId, suffix: bool) -> Result<()> {
        self.expect(text, &Type::String)?;
        self.expect(affix, &Type::String)?;
        let heap = self.types.string_heap();
        let i = self.text_index.expect("scratch locals");
        let n = i + 1;
        let offset = i + 2;
        self.out.extend([0x02, I32]); // block (result i32)
        int_const(self.out, I32, 0);
        self.array_len(affix)?;
        index(self.out, 0x22, n);
        self.array_len(text)?;
        self.out.extend([0x4b, 0x0d, 0, 0x1a]); // affix_len > text_len -> false
        if suffix {
            self.array_len(text)?;
            index(self.out, GET, n);
            self.out.push(0x6b);
            index(self.out, SET, offset);
        } else {
            int_const(self.out, I32, 0);
            index(self.out, SET, offset);
        }
        int_const(self.out, I32, 0);
        index(self.out, SET, i);
        self.out.extend([0x03, EMPTY]); // loop
        int_const(self.out, I32, 1);
        index(self.out, GET, i);
        index(self.out, GET, n);
        self.out.extend([0x4f, 0x0d, 1, 0x1a]); // i >= n -> true
        int_const(self.out, I32, 0);
        self.get(text)?;
        index(self.out, GET, offset);
        index(self.out, GET, i);
        self.out.push(0x6a);
        self.gc_index(ARRAY_GET_U, heap);
        self.get(affix)?;
        index(self.out, GET, i);
        self.gc_index(ARRAY_GET_U, heap);
        self.out.extend([0x47, 0x0d, 1, 0x1a]); // mismatch -> false
        index(self.out, GET, i);
        int_const(self.out, I32, 1);
        self.out.push(0x6a);
        index(self.out, SET, i);
        self.out.extend([0x0c, 0, END, UNREACHABLE, END]);
        Ok(())
    }

    fn string_equal(&mut self, left: ValueId, right: ValueId, result: ValueId) -> Result<()> {
        self.expect(left, &Type::String)?;
        self.expect(right, &Type::String)?;
        let local = self.value(result)?.local.expect("string equality has an i32 result local");
        let heap = self.types.string_heap();
        self.out.extend([0x02, I32]); // block (result i32)
        int_const(self.out, I32, 1);
        self.get(left)?;
        self.get(right)?;
        self.out.push(0xd3); // ref.eq
        self.out.extend([0x0d, 0, 0x1a]); // same array -> true
        int_const(self.out, I32, 0);
        self.array_len(left)?;
        index(self.out, 0x22, local);
        self.array_len(right)?;
        self.out.push(0x47); // i32.ne
        self.out.extend([0x0d, 0, 0x1a]); // different lengths -> false
        self.out.extend([0x03, 0x40]); // loop
        int_const(self.out, I32, 1);
        index(self.out, GET, local);
        self.out.extend([0x45, 0x0d, 1, 0x1a]); // exhausted -> true
        index(self.out, GET, local);
        int_const(self.out, I32, 1);
        self.out.push(0x6b); // i32.sub
        index(self.out, SET, local);
        int_const(self.out, I32, 0);
        for text in [left, right] {
            self.get(text)?;
            index(self.out, GET, local);
            self.gc_index(ARRAY_GET_U, heap);
        }
        self.out.extend([0x47, 0x0d, 1, 0x1a, 0x0c, 0, END, UNREACHABLE, END]);
        Ok(())
    }

    fn string_concat(&mut self, left: ValueId, right: ValueId, result: ValueId) -> Result<()> {
        self.expect(left, &Type::String)?;
        self.expect(right, &Type::String)?;
        let local = self.value(result)?.local.expect("string concatenation has a reference result local");
        let heap = self.types.string_heap();
        for text in [left, right] {
            self.array_len(text)?;
            self.out.push(0xad); // i64.extend_i32_u
        }
        self.out.push(0x7c); // i64.add
        int_const(self.out, I64, 1i64 << 32);
        self.int_cmp(I64, 0x4f); // i64.ge_u
        self.trap_if();
        self.array_len(left)?;
        self.array_len(right)?;
        self.out.push(0x6a); // i32.add (fits after the check above)
        self.gc_index(ARRAY_NEW_DEFAULT, heap);
        index(self.out, SET, local);
        for (start, text) in [(None, left), (Some(left), right)] {
            index(self.out, GET, local);
            if let Some(start) = start { self.array_len(start)?; } else { int_const(self.out, I32, 0); }
            self.get(text)?;
            int_const(self.out, I32, 0);
            self.array_len(text)?;
            self.gc_index(ARRAY_COPY, heap);
            self.reloc_index(RelocKind::TypeUnsigned, heap);
        }
        Ok(())
    }

    fn intrinsic(&mut self, op: Intrinsic, args: &[ValueId], ty: &Type, result: ValueId) -> Result<()> {
        use Intrinsic::*;
        use IntWidth::{U32, U64};
        let invalid = || format!("unsupported intrinsic {op:?} with {} operands and result type {ty:?}", args.len());
        match (op, args, ty) {
            (StrByteLen, &[text], ty) if *ty == USIZE => {
                self.expect(text, &Type::String)?;
                self.array_len(text)?;
                self.out.push(0xad); // i64.extend_i32_u
            }
            (StrCharCount, &[text], ty) if *ty == USIZE => self.string_char_count(text, result)?,
            (StrByteAt, &[text, i], Type::Int(IntWidth::U8)) => {
                self.expect(text, &Type::String)?;
                let heap = self.types.string_heap();
                self.check_index(i, |this| this.array_len(text))?;
                self.get(text)?;
                self.get(i)?;
                self.out.push(0xa7);
                self.gc_index(ARRAY_GET_U, heap);
            }
            (StrEq, &[left, right], Type::Bool) => self.string_equal(left, right, result)?,
            (StrLt, &[left, right], Type::Bool) => self.string_less(left, right)?,
            (StrStartsWith, &[text, prefix], Type::Bool) => self.string_affix(text, prefix, false)?,
            (StrEndsWith, &[text, suffix], Type::Bool) => self.string_affix(text, suffix, true)?,
            (StrContains, &[hay, needle], Type::Bool) => self.string_index_of(hay, needle, true)?,
            (StrIndexOf, &[hay, needle], Type::Int(IntWidth::I64)) => self.string_index_of(hay, needle, false)?,
            (StrParseI64, &[text], Type::Int(IntWidth::I64)) => self.string_parse_i64(text, result)?,
            (StrFromBool, &[flag], Type::String) => {
                self.expect(flag, &Type::Bool)?;
                let heap = self.types.string_heap();
                let t_global = self.globals.literal("true", self.types)?;
                let f_global = self.globals.literal("false", self.types)?;
                self.out.push(0x23);
                self.reloc_index(RelocKind::Global, t_global);
                self.out.push(REF_AS_NON_NULL);
                self.out.push(0x23);
                self.reloc_index(RelocKind::Global, f_global);
                self.out.push(REF_AS_NON_NULL);
                self.get(flag)?;
                self.out.extend([0x1c, 1]); // typed select
                self.value_type(WasmType::Ref(heap), false);
            }
            (Identical, &[a, b], Type::Bool) => {
                let ta = self.value(a)?.ty;
                let tb = self.value(b)?.ty;
                let ra = self.types.repr(ta)?;
                let rb = self.types.repr(tb)?;
                match (ra, rb) {
                    (Some(WasmType::Ref(_)), Some(WasmType::Ref(_))) => {
                        self.get(a)?;
                        self.get(b)?;
                        self.out.push(0xd3); // ref.eq
                    }
                    (Some(WasmType::Scalar(ka)), Some(WasmType::Scalar(kb))) if ka == kb => {
                        match ka {
                            I32 => {
                                self.get(a)?;
                                self.get(b)?;
                                self.out.push(0x46);
                            }
                            I64 => {
                                self.get(a)?;
                                self.get(b)?;
                                self.out.push(0x51);
                            }
                            F32 => {
                                // Bitwise identity: NaN === NaN (same bit pattern), -0.0 !== +0.0
                                self.get(a)?;
                                self.out.push(0xbc); // i32.reinterpret_f32
                                self.get(b)?;
                                self.out.push(0xbc); // i32.reinterpret_f32
                                self.out.push(0x46); // i32.eq
                            }
                            F64 => {
                                self.get(a)?;
                                self.out.push(0xbd); // i64.reinterpret_f64
                                self.get(b)?;
                                self.out.push(0xbd); // i64.reinterpret_f64
                                self.out.push(0x51); // i64.eq
                            }
                            _ => unreachable!(),
                        }
                    }
                    (None, None) => int_const(self.out, I32, 1),
                    _ => int_const(self.out, I32, 0),
                }
            }
            (SliceCopy, &[dst, src], Type::Unit) => {
                let dst_ty = self.value(dst)?.ty;
                let src_ty = self.value(src)?.ty;
                if matches!(dst_ty, Type::ReadSlice(_)) {
                    return Err("slice-copy! cannot mutate an immutable ReadSlice".into());
                }
                let Some(elem) = slice_element_type(dst_ty) else { return Err(invalid()); };
                let Some(src_elem) = slice_element_type(src_ty) else { return Err(invalid()); };
                if elem != src_elem { return Err(invalid()); }
                let WasmType::Ref(arr_heap) = self.types.array_repr(elem)? else { unreachable!() };
                let view = self.types.view_repr(elem)?;
                let dl = self.value(dst)?.local.expect("dst view local");
                let sl = self.value(src)?.local.expect("src view local");
                // Bounds check: dst.len >= src.len
                self.view_field(dl, view, VIEW_LENGTH);
                self.view_field(sl, view, VIEW_LENGTH);
                self.out.push(0x49); // i32.lt_u
                self.raise_text_if("BoundsError: destination slice shorter than source slice")?;
                self.view_field(dl, view, VIEW_OWNER);
                self.view_field(dl, view, VIEW_START);
                self.view_field(sl, view, VIEW_OWNER);
                self.view_field(sl, view, VIEW_START);
                self.view_field(sl, view, VIEW_LENGTH);
                self.gc_index(ARRAY_COPY, arr_heap);
                self.reloc_index(RelocKind::TypeUnsigned, arr_heap);
            }
            (SliceFill, &[dst, val], Type::Unit) => {
                let dst_ty = self.value(dst)?.ty;
                if matches!(dst_ty, Type::ReadSlice(_)) {
                    return Err("slice-fill! cannot mutate an immutable ReadSlice".into());
                }
                let Some(elem) = slice_element_type(dst_ty) else { return Err(invalid()); };
                self.expect(val, elem)?;
                let WasmType::Ref(arr_heap) = self.types.array_repr(elem)? else { unreachable!() };
                let view = self.types.view_repr(elem)?;
                let dl = self.value(dst)?.local.expect("dst view local");
                let i = self.text_index.expect("scratch locals");
                let n = i + 1;
                let off = i + 2;
                self.view_field(dl, view, VIEW_LENGTH);
                index(self.out, SET, n);
                self.view_field(dl, view, VIEW_START);
                index(self.out, SET, off);
                int_const(self.out, I32, 0);
                index(self.out, SET, i);
                self.out.extend([0x02, EMPTY, 0x03, EMPTY]);
                index(self.out, GET, i);
                index(self.out, GET, n);
                self.out.extend([0x4f, 0x0d, 1]); // i >= n -> break
                self.view_field(dl, view, VIEW_OWNER);
                index(self.out, GET, off);
                index(self.out, GET, i);
                self.out.push(0x6a);
                self.array_element(val, elem)?;
                self.gc_index(ARRAY_SET, arr_heap);
                index(self.out, GET, i);
                int_const(self.out, I32, 1);
                self.out.push(0x6a);
                index(self.out, SET, i);
                self.out.extend([0x0c, 0, END, END]);
            }
            (IdentityHash, &[value], Type::Int(U64)) => {
                let vty = self.value(value)?.ty;
                match self.types.repr(vty)? {
                    Some(WasmType::Ref(_) | WasmType::NullableRef(_) | WasmType::Struct) => {
                        self.get(value)?;
                        self.out.extend([GC, EXTERN_CONVERT_ANY]);
                        self.out.push(CALL);
                        self.reloc_index(RelocKind::PlatformIdHash, 1);
                    }
                    Some(WasmType::Scalar(k)) => {
                        self.get(value)?;
                        match k {
                            I32 => self.out.push(0xad), // i64.extend_i32_u
                            I64 => {}
                            F32 => self.out.extend([0xbc, 0xad]),
                            F64 => self.out.push(0xbd),
                            _ => unreachable!(),
                        }
                        // splitmix64 mixing on scalar bits
                        int_const(self.out, I64, 0x9e37_79b9_7f4a_7c15u64 as i64);
                        self.out.push(0x7c); // i64.add
                        int_const(self.out, I64, 0xbf58_476d_1ce4_e5b9u64 as i64);
                        self.out.push(0x7e); // i64.mul
                    }
                    None => int_const(self.out, I64, 0),
                }
            }
            (AnyTypeName, &[value], Type::String) => {
                self.any_type_name(value)?;
            }
            (GcCollect, &[], Type::Unit) => {}
            (GcLiveBytes, &[], ty) if *ty == USIZE || *ty == Type::Int(U64) => {
                if let Some(g) = self.globals.gc_live_bytes {
                    self.out.push(0x23); // global.get
                    self.reloc_index(RelocKind::Global, g);
                } else {
                    int_const(self.out, I64, 0);
                }
            }
            (V4U64Add | V4F64Add | V4F64Mul, &[a, b], Type::Array { elem, len: 4 }) => {
                let kind = match op {
                    V4U64Add => V4SimdKind::U64Add,
                    V4F64Add => V4SimdKind::F64Add,
                    V4F64Mul => V4SimdKind::F64Mul,
                    _ => unreachable!(),
                };
                self.expect(a, ty)?;
                self.expect(b, ty)?;
                self.get(a)?;
                self.get(b)?;
                let helper = self.funcs.v4_simd(kind, elem, self.types)?;
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, helper);
                self.record_gc_alloc_const(48);
            }
            (NativeThreadSpawn, &[_], Type::Int(IntWidth::I64)) => int_const(self.out, I64, 0),
            (NativeThreadJoin, &[_], Type::Any) => self.out.push(UNREACHABLE),
            (NativeLockAcquire | NativeLockRelease | NativeChanUnlockWait | NativeChanNotify, &[], Type::Unit) => {}
            (NativeIsolateExport, &[_], Type::Int(IntWidth::I64)) => int_const(self.out, I64, 0),
            (NativeIsolateImport, &[_], Type::Any) => self.out.push(UNREACHABLE),
            (NativeRawAlloc, &[_], Type::Int(IntWidth::I64)) => int_const(self.out, I64, 0),
            (NativeRawLoad, &[_, _], Type::Int(IntWidth::I64)) => int_const(self.out, I64, 0),
            (NativeRawStore, &[_, _, _], Type::Unit) => {}
            (NativeJitCall, &[_, _, _], Type::Any) => self.out.push(UNREACHABLE),
            (op, args, ty) if platform_op_code(op).is_some() => {
                self.emit_platform_intrinsic(op, args, ty)?;
            }
            (StrFromI64 | StrFromU64, &[value], Type::String) => {
                let signed = op == StrFromI64;
                self.expect(value, &Type::Int(if signed { IntWidth::I64 } else { U64 }))?;
                self.get(value)?;
                int_const(self.out, I32, i64::from(signed));
                let formatter = self.funcs.decimal(self.types);
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, formatter);
            }
            (CellNew, &[value], Type::Cell(elem)) => {
                self.expect(value, elem)?;
                let Some(WasmType::Ref(id)) = self.types.repr(ty)? else { unreachable!() };
                if self.value(value)?.null {
                    if let Some(elem_repr) = self.types.repr(elem)? {
                        default_value(self.out, self.relocations.as_deref_mut(), elem_repr);
                    }
                } else {
                    self.get(value)?;
                }
                self.gc_index(STRUCT_NEW, id);
                self.record_gc_alloc_const(16);
            }
            (CellGet, &[cell], _) => {
                let cell_ty = self.value(cell)?.ty;
                let Type::Cell(elem) = cell_ty else { return Err(invalid()); };
                if !compatible(elem.as_ref(), ty, self.types.definitions()) { return Err(invalid()); }
                if *ty != Type::Unit {
                    let Some(WasmType::Ref(id)) = self.types.repr(cell_ty)? else { unreachable!() };
                    self.get(cell)?;
                    self.struct_field(struct_get(ty), id, 0);
                    if matches!(self.types.repr(ty)?, Some(WasmType::Ref(_))) {
                        self.out.push(REF_AS_NON_NULL);
                    }
                }
            }
            (CellSet, &[cell, value], Type::Unit) => {
                let cell_ty = self.value(cell)?.ty;
                let Type::Cell(elem) = cell_ty else { return Err(invalid()); };
                self.expect(value, elem)?;
                if **elem != Type::Unit {
                    let Some(WasmType::Ref(id)) = self.types.repr(cell_ty)? else { unreachable!() };
                    self.get(cell)?;
                    self.get(value)?;
                    self.gc_index(STRUCT_SET, id);
                    self.out.push(0);
                }
            }
            (BufAsSlice, &[owner], Type::Slice(elem)) |
            (BufAsReadSlice | FrozenAsReadSlice, &[owner], Type::ReadSlice(elem)) => self.whole_view(owner, elem)?,
            (SliceSub, &[base, start, end], Type::Slice(_) | Type::ReadSlice(_)) => self.subview(base, start, end, ty)?,
            (BufNew, &[length, init], _) if let Some((elem, len)) = array_element_type(ty) => {
                let WasmType::Ref(id) = self.types.array_repr(elem)? else { unreachable!() };
                self.array_element(init, elem)?;
                if let Some(len) = len {
                    self.expect(length, &USIZE)?;
                    self.get(length)?;
                    int_const(self.out, I64, len as i64);
                    self.int_cmp(I64, 0x47); // ne
                    self.raise_text_if("BoundsError: fixed array length mismatch")?;
                    int_const(self.out, I32, len as i64);
                } else {
                    self.narrow_usize(length, 1u64 << 32)?;
                }
                self.gc_index(ARRAY_NEW, id);
                let stride = flisp_ir::native_element_stride(elem) as i64;
                if let Some(len) = len {
                    self.record_gc_alloc_const(16 + (len as i64) * stride);
                } else if let Some(g) = self.globals.gc_live_bytes {
                    self.out.push(0x23);
                    self.reloc_index(RelocKind::Global, g);
                    self.get(length)?;
                    int_const(self.out, I64, stride);
                    self.out.push(0x7e); // i64.mul
                    int_const(self.out, I64, 16);
                    self.out.push(0x7c); // i64.add
                    self.out.push(0x7c); // i64.add
                    self.out.push(0x24);
                    self.reloc_index(RelocKind::Global, g);
                }
            }
            (BufNewZeroed, &[length], Type::Buffer(elem)) => {
                let WasmType::Ref(id) = self.types.array_repr(elem)? else { unreachable!() };
                self.narrow_usize(length, 1u64 << 32)?;
                self.gc_index(ARRAY_NEW_DEFAULT, id);
                if let Some(g) = self.globals.gc_live_bytes {
                    let stride = flisp_ir::native_element_stride(elem) as i64;
                    self.out.push(0x23);
                    self.reloc_index(RelocKind::Global, g);
                    self.get(length)?;
                    int_const(self.out, I64, stride);
                    self.out.push(0x7e);
                    int_const(self.out, I64, 16);
                    self.out.push(0x7c);
                    self.out.push(0x7c);
                    self.out.push(0x24);
                    self.reloc_index(RelocKind::Global, g);
                }
            }
            (BitAnd | BitOr | BitXor, &[a, b], Type::Bool) => {
                self.expect(a, &Type::Bool)?;
                self.expect(b, &Type::Bool)?;
                self.get(a)?;
                self.get(b)?;
                self.out.push(match op { BitAnd => 0x71, BitOr => 0x72, BitXor => 0x73, _ => unreachable!() });
            }
            (IntAdd | IntSub | IntMul | IntDiv | IntRem | BitAnd | BitOr | BitXor, &[a, b], Type::Int(w)) => {
                self.expect(a, ty)?;
                self.expect(b, ty)?;
                let k = int_repr(*w);
                let signed = w.is_signed();
                let arithmetic = match op {
                    IntAdd => 0x6a, IntSub => 0x6b, IntMul => 0x6c,
                    IntDiv => 0x6d + u8::from(!signed),
                    IntRem => 0x6f + u8::from(!signed),
                    BitAnd => 0x71, BitOr => 0x72, BitXor => 0x73,
                    _ => unreachable!(),
                };
                let divides = matches!(op, IntDiv | IntRem);
                if divides {
                    self.get(b)?;
                    self.out.push(if k == I64 { 0x50 } else { 0x45 }); // eqz
                    self.raise_text_if("ArithmeticError: division by zero")?;
                }
                // Wasm traps on signed division at the machine width, but
                // never on MIN % -1. Flisp rejects both at the declared width.
                if divides && signed {
                    self.get(a)?;
                    int_const(self.out, k, int_limits(*w).0);
                    self.int_cmp(k, 0x46);
                    self.get(b)?;
                    int_const(self.out, k, -1);
                    self.int_cmp(k, 0x46);
                    self.out.push(0x71);
                    self.raise_text_if("ArithmeticError: signed integer division overflow (MIN / -1)")?;
                }
                self.get(a)?;
                self.get(b)?;
                self.int_op(k, arithmetic);
                if matches!(op, IntAdd | IntSub | IntMul) {
                    self.normalize(*w);
                }
            }
            (IntNeg | BitNot, &[a], Type::Int(w)) => {
                self.expect(a, ty)?;
                let k = int_repr(*w);
                if op == IntNeg {
                    int_const(self.out, k, 0);
                    self.get(a)?;
                    self.int_op(k, 0x6b);
                    self.normalize(*w);
                } else {
                    self.get(a)?;
                    self.normalized_const(*w, -1);
                    self.int_op(k, 0x73);
                }
            }
            (SaturatingAdd | SaturatingSub | SaturatingMul, &[a, b], Type::Int(w)) => {
                self.expect(a, ty)?;
                self.expect(b, ty)?;
                self.saturating(op, *w, a, b, self.value(result)?.local.unwrap())?;
            }
            (Shl | Shr | Rotl | Rotr, &[a, n], Type::Int(w)) => {
                self.expect(a, ty)?;
                self.expect(n, &Type::Int(U32))?;
                self.shift(op, *w, a, n)?;
            }
            (Clz | Ctz | Popcnt, &[a], Type::Int(U32)) => {
                let Type::Int(w) = *self.value(a)?.ty else { return Err(invalid()); };
                let k = int_repr(w);
                self.get(a)?;
                if w.bits() < 32 {
                    if op == Ctz {
                        // Make the narrow-width zero case return the bit width.
                        int_const(self.out, I32, 1 << w.bits());
                        self.out.push(0x72);
                    } else if w.is_signed() {
                        self.mask(w.bits());
                    }
                }
                self.int_op(k, match op { Clz => 0x67, Ctz => 0x68, _ => 0x69 });
                if k == I64 {
                    self.out.push(0xa7); // i32.wrap_i64
                } else if op == Clz && w.bits() < 32 {
                    int_const(self.out, I32, i64::from(32 - w.bits()));
                    self.out.push(0x6b);
                }
            }
            (BigFromI64, &[a], Type::BigInt) => {
                self.expect(a, &Type::Int(IntWidth::I64))?;
                self.get(a)?;
                let rt = self.funcs.bigint(self.types, self.globals)?;
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, rt.from_i64);
            }
            (BigToI64, &[a], Type::Int(IntWidth::I64)) => {
                self.expect(a, &Type::BigInt)?;
                self.get(a)?;
                let rt = self.funcs.bigint(self.types, self.globals)?;
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, rt.to_i64);
            }
            (BigToString, &[a], Type::String) => {
                self.expect(a, &Type::BigInt)?;
                self.get(a)?;
                let rt = self.funcs.bigint(self.types, self.globals)?;
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, rt.to_string);
            }
            (BigHash, &[a], Type::Int(IntWidth::U64)) => {
                self.expect(a, &Type::BigInt)?;
                self.get(a)?;
                let rt = self.funcs.bigint(self.types, self.globals)?;
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, rt.hash);
            }
            (BigNeg, &[a], Type::BigInt) => {
                self.expect(a, &Type::BigInt)?;
                self.get(a)?;
                let rt = self.funcs.bigint(self.types, self.globals)?;
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, rt.neg);
            }
            (BigAdd | BigSub | BigMul, &[a, b], Type::BigInt) => {
                self.expect(a, &Type::BigInt)?;
                self.expect(b, &Type::BigInt)?;
                self.get(a)?;
                self.get(b)?;
                let rt = self.funcs.bigint(self.types, self.globals)?;
                let helper = match op {
                    BigAdd => rt.add,
                    BigSub => rt.sub,
                    _ => rt.mul,
                };
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, helper);
            }
            (BigDiv | BigRem, &[a, b], Type::BigInt) => {
                self.expect(a, &Type::BigInt)?;
                self.expect(b, &Type::BigInt)?;
                self.get(a)?;
                self.get(b)?;
                int_const(self.out, I32, i64::from(op == BigRem));
                let rt = self.funcs.bigint(self.types, self.globals)?;
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, rt.div_rem);
            }
            (BigPow, &[base, exp], Type::BigInt) => {
                self.expect(base, &Type::BigInt)?;
                self.get(base)?;
                let exp_ty = self.value(exp)?.ty;
                self.get(exp)?;
                if let Type::Int(w) = *exp_ty {
                    if int_repr(w) == I32 {
                        self.out.push(if w.is_signed() { 0xac } else { 0xad }); // i64.extend_i32_s / _u
                    }
                }
                let rt = self.funcs.bigint(self.types, self.globals)?;
                self.out.push(CALL);
                self.reloc_index(RelocKind::Function, rt.pow);
            }
            (StructuralEq, &[a, b], Type::Bool) if *self.value(a)?.ty == Type::BigInt => {
                self.compare(Eq, a, b)?;
            }
            (StructuralEq, &[a, b], Type::Bool) if *self.value(a)?.ty == Type::String => {
                self.string_equal(a, b, result)?;
            }
            (Eq | Ne | Lt | Le | Gt | Ge, &[a, b], Type::Bool) => self.compare(op, a, b)?,
            (FAdd | FSub | FMul | FDiv | FMin | FMax, &[a, b], Type::Float(w)) => {
                self.expect(a, ty)?;
                self.expect(b, ty)?;
                let offset = if *w == FloatWidth::F64 { 0x0e } else { 0 };
                let opcode = match op {
                    FAdd => 0x92, FSub => 0x93, FMul => 0x94, FDiv => 0x95, FMin => 0x96, _ => 0x97,
                };
                let number_minmax = matches!(op, FMin | FMax);
                if number_minmax {
                    // Unlike Wasm min/max, Flisp's min/max ignore a single NaN.
                    // Select the numeric operand in that case; the Wasm op
                    // handles signed zero and normal values in either order.
                    self.get(b)?;
                    self.get(a)?;
                }
                self.get(a)?;
                self.get(b)?;
                self.out.push(opcode + offset);
                if number_minmax {
                    let ne = if *w == FloatWidth::F64 { 0x62 } else { 0x5c };
                    for v in [b, a] {
                        self.get(v)?;
                        self.get(v)?;
                        self.out.extend([ne, 0x1b]);
                    }
                }
            }
            (FAbs | FNeg | FCeil | FFloor | FSqrt, &[a], Type::Float(w)) => {
                self.expect(a, ty)?;
                self.get(a)?;
                let base = match op { FAbs => 0x8b, FNeg => 0x8c, FCeil => 0x8d, FFloor => 0x8e, _ => 0x91 };
                self.out.push(base + if *w == FloatWidth::F64 { 0x0e } else { 0 });
            }
            (IntCast, &[a], Type::Int(dst)) => {
                let Type::Int(src) = *self.value(a)?.ty else { return Err(invalid()); };
                self.get(a)?;
                match (int_repr(src), int_repr(*dst)) {
                    (I32, I64) => self.out.push(0xac + u8::from(!src.is_signed())),
                    (I64, I32) => self.out.push(0xa7),
                    _ => {}
                }
                self.normalize(*dst);
            }
            (FloatCast, &[a], Type::Float(dst)) => {
                let Type::Float(src) = *self.value(a)?.ty else { return Err(invalid()); };
                self.get(a)?;
                if src != *dst {
                    self.out.push(if *dst == FloatWidth::F32 { 0xb6 } else { 0xbb });
                }
            }
            (IntToFloat, &[a], Type::Float(dst)) => {
                let Type::Int(src) = *self.value(a)?.ty else { return Err(invalid()); };
                self.get(a)?;
                let opcode = if *dst == FloatWidth::F32 { 0xb2 } else { 0xb7 };
                self.out.push(opcode + 2 * u8::from(src.bits() == 64) + u8::from(!src.is_signed()));
            }
            (FloatToInt, &[a], Type::Int(dst)) => {
                let Type::Float(src) = *self.value(a)?.ty else { return Err(invalid()); };
                self.get(a)?;
                let opcode = 4 * u8::from(dst.bits() == 64) + 2 * u8::from(src == FloatWidth::F64) + u8::from(!dst.is_signed());
                self.out.extend([0xfc, opcode]); // trunc_sat
                if dst.bits() < 32 {
                    let local = self.value(result)?.local.unwrap();
                    let (lo, hi) = int_limits(*dst);
                    index(self.out, SET, local);
                    if dst.is_signed() {
                        self.clamp_i32(local, lo, 0x48);
                        index(self.out, SET, local);
                    }
                    self.clamp_i32(local, hi, if dst.is_signed() { 0x4a } else { 0x4b });
                }
            }
            (BitcastF64ToU64, &[a], Type::Int(U64)) => self.simple_unary(a, &Type::Float(FloatWidth::F64), 0xbd)?,
            (BitcastU64ToF64, &[a], Type::Float(FloatWidth::F64)) => self.simple_unary(a, &Type::Int(U64), 0xbf)?,
            (BitcastF32ToU32, &[a], Type::Int(U32)) => self.simple_unary(a, &Type::Float(FloatWidth::F32), 0xbc)?,
            (BitcastU32ToF32, &[a], Type::Float(FloatWidth::F32)) => self.simple_unary(a, &Type::Int(U32), 0xbe)?,
            (BoolNot, &[a], Type::Bool) => self.simple_unary(a, &Type::Bool, 0x45)?,
            (CharToU32, &[a], Type::Int(U32)) => {
                self.expect(a, &Type::Char)?;
                self.get(a)?;
            }
            (U32ToChar, &[a], Type::Char) => {
                self.expect(a, &Type::Int(U32))?;
                self.invalid_char(a)?;
                self.raise_text_if("ArithmeticError: invalid Unicode scalar")?;
                self.get(a)?;
            }
            (Fma | FSin | FCos | FExp | FLog, _, _) => {
                return Err(format!("unsupported intrinsic {op:?}; no equivalent Wasm core operation"));
            }
            _ => return Err(invalid()),
        }
        Ok(())
    }

    fn record_gc_alloc_const(&mut self, bytes: i64) {
        if let Some(g) = self.globals.gc_live_bytes {
            self.out.push(0x23); // global.get
            self.reloc_index(RelocKind::Global, g);
            int_const(self.out, I64, bytes);
            self.out.push(0x7c); // i64.add
            self.out.push(0x24); // global.set
            self.reloc_index(RelocKind::Global, g);
        }
    }

    fn simple_unary(&mut self, arg: ValueId, ty: &Type, opcode: u8) -> Result<()> {
        self.expect(arg, ty)?;
        self.get(arg)?;
        self.out.push(opcode);
        Ok(())
    }

    fn int_op(&mut self, kind: u8, i32_opcode: u8) {
        self.out.push(i32_opcode + if kind == I64 { 0x12 } else { 0 });
    }

    fn int_cmp(&mut self, kind: u8, i32_opcode: u8) {
        self.out.push(i32_opcode + if kind == I64 { 0x0b } else { 0 });
    }

    fn compare(&mut self, op: Intrinsic, a: ValueId, b: ValueId) -> Result<()> {
        use Intrinsic::*;
        let ty = self.value(a)?.ty;
        self.expect(b, ty)?;
        if *ty == Type::Unit {
            let result = match op {
                Eq => 1, Ne => 0,
                _ => return Err(format!("unsupported {op:?} on Unit")),
            };
            int_const(self.out, I32, result);
            return Ok(());
        }
        if *ty == Type::BigInt {
            self.get(a)?;
            self.get(b)?;
            let rt = self.funcs.bigint(self.types, self.globals)?;
            self.out.push(CALL);
            self.reloc_index(RelocKind::Function, rt.cmp);
            int_const(self.out, I32, 0);
            let opcode = match op {
                Eq => 0x46, Ne => 0x47, Lt => 0x48, Gt => 0x4a, Le => 0x4c, Ge => 0x4e,
                _ => unreachable!(),
            };
            self.out.push(opcode);
            return Ok(());
        }
        self.get(a)?;
        self.get(b)?;
        if let Type::Float(w) = *ty {
            let base = match op { Eq => 0x5b, Ne => 0x5c, Lt => 0x5d, Gt => 0x5e, Le => 0x5f, Ge => 0x60, _ => unreachable!() };
            self.out.push(base + if w == FloatWidth::F64 { 6 } else { 0 });
        } else {
            let (kind, unsigned) = match *ty {
                Type::Int(w) => (int_repr(w), u8::from(!w.is_signed())),
                Type::Bool | Type::Char => (I32, 1),
                _ => return Err(format!("unsupported {op:?} on {ty:?}")),
            };
            let opcode = match op {
                Eq => 0x46, Ne => 0x47, Lt => 0x48 + unsigned, Gt => 0x4a + unsigned,
                Le => 0x4c + unsigned, Ge => 0x4e + unsigned, _ => unreachable!(),
            };
            self.int_cmp(kind, opcode);
        }
        Ok(())
    }

    fn mask(&mut self, bits: u32) {
        int_const(self.out, I32, (1 << bits) - 1);
        self.out.push(0x71); // i32.and
    }

    fn shift(&mut self, op: Intrinsic, width: IntWidth, a: ValueId, n: ValueId) -> Result<()> {
        use Intrinsic::*;
        let kind = int_repr(width);
        let bits = width.bits();
        if matches!(op, Shl | Shr) {
            // Unlike Flisp shifts, Wasm masks its shift count.
            self.get(n)?;
            int_const(self.out, I32, i64::from(bits));
            self.out.push(0x4f); // i32.ge_u
            self.raise_numeric_if(NumericError::Shift, |this| {
                this.get(n)?;
                this.out.push(0xad); // i64.extend_i32_u
                Ok(())
            })?;
        }
        if bits < 32 && matches!(op, Rotl | Rotr) {
            // Both directions operate on zero-extended narrow bits, with the
            // complementary shift reduced modulo the *source* width.
            let left = 0x74;
            let right = 0x76;
            for (shift, reverse) in if op == Rotl { [(left, false), (right, true)] } else { [(right, false), (left, true)] } {
                self.get(a)?;
                if width.is_signed() {
                    self.mask(bits);
                }
                if reverse {
                    int_const(self.out, I32, 0);
                }
                self.get(n)?;
                if reverse {
                    self.out.push(0x6b); // -n
                }
                self.mask(bits.trailing_zeros()); // n & (bits - 1)
                self.out.push(shift);
            }
            self.out.push(0x72);
            self.normalize(width);
        } else {
            self.get(a)?;
            self.get(n)?;
            if kind == I64 {
                self.out.push(0xad); // i64.extend_i32_u
            }
            self.int_op(kind, match op {
                Shl => 0x74,
                Shr => 0x75 + u8::from(!width.is_signed()),
                Rotl => 0x77,
                Rotr => 0x78,
                _ => unreachable!(),
            });
            if op == Shl {
                self.normalize(width);
            }
        }
        Ok(())
    }

    fn clamp_i32(&mut self, local: usize, bound: i64, compare: u8) {
        int_const(self.out, I32, bound);
        index(self.out, GET, local);
        index(self.out, GET, local);
        int_const(self.out, I32, bound);
        self.out.extend([compare, 0x1b]);
    }

    fn saturating(&mut self, op: Intrinsic, width: IntWidth, a: ValueId, b: ValueId, local: usize) -> Result<()> {
        use Intrinsic::*;
        let kind = int_repr(width);
        let (lo, hi) = int_limits(width);
        let signed = width.is_signed();
        self.get(a)?;
        self.get(b)?;
        self.int_op(kind, match op { SaturatingAdd => 0x6a, SaturatingSub => 0x6b, _ => 0x6c });
        self.normalize(width);
        index(self.out, SET, local);

        // Stack: the saturation bound, then the wrapping result, then the
        // overflow predicate. Select the bound only when overflow occurs.
        if signed {
            int_const(self.out, kind, lo);
            int_const(self.out, kind, hi);
            self.get(a)?;
            if op == SaturatingMul {
                self.get(b)?;
                self.int_op(kind, 0x73); // the XOR sign is the exact product's sign
            }
            int_const(self.out, kind, 0);
            self.int_cmp(kind, 0x48);
            self.out.push(0x1b);
        } else {
            int_const(self.out, kind, if op == SaturatingSub { 0 } else { hi });
        }
        index(self.out, GET, local);
        match op {
            SaturatingAdd | SaturatingSub if signed => {
                // For addition, both operands differ from the result sign.
                // For subtraction, the operands and the minuend/result differ.
                self.get(a)?;
                if op == SaturatingAdd {
                    index(self.out, GET, local);
                    self.int_op(kind, 0x73);
                    self.get(b)?;
                } else {
                    self.get(b)?;
                    self.int_op(kind, 0x73);
                    self.get(a)?;
                }
                index(self.out, GET, local);
                self.int_op(kind, 0x73);
                self.int_op(kind, 0x71);
                int_const(self.out, kind, 0);
                self.int_cmp(kind, 0x48);
            }
            SaturatingAdd => {
                index(self.out, GET, local);
                self.get(a)?;
                self.int_cmp(kind, 0x49);
            }
            SaturatingSub => {
                self.get(a)?;
                self.get(b)?;
                self.int_cmp(kind, 0x49);
            }
            SaturatingMul => {
                self.get(b)?;
                self.out.push(if kind == I32 { 0x45 } else { 0x50 }); // eqz
                self.out.extend([0x04, I32]);
                int_const(self.out, I32, 0);
                self.out.push(0x05);
                if signed {
                    // Avoid the one input (MIN/-1) which could make the
                    // overflow test itself trap.
                    self.get(b)?;
                    int_const(self.out, kind, -1);
                    self.int_cmp(kind, 0x46);
                    self.out.extend([0x04, I32]);
                    self.get(a)?;
                    int_const(self.out, kind, lo);
                    self.int_cmp(kind, 0x46);
                    self.out.push(0x05);
                }
                index(self.out, GET, local);
                self.get(b)?;
                self.int_op(kind, 0x6d + u8::from(!signed));
                self.get(a)?;
                self.int_cmp(kind, 0x47);
                if signed {
                    self.out.push(END);
                }
                self.out.push(END);
            }
            _ => unreachable!(),
        }
        self.out.push(0x1b);
        Ok(())
    }

    fn constant(&mut self, c: &'a SsaConst, ty: &Type) -> Result<()> {
        match (c, ty) {
            (SsaConst::Int(v, w), Type::Int(t)) if w == t => self.normalized_const(*w, *v),
            (SsaConst::UInt(v, w), Type::Int(t)) if w == t => self.normalized_const(*w, *v as i64),
            (SsaConst::Float(v, FloatWidth::F32), Type::Float(FloatWidth::F32)) => {
                self.out.push(0x43);
                self.out.extend_from_slice(&(*v as f32).to_le_bytes());
            }
            (SsaConst::Float(v, FloatWidth::F64), Type::Float(FloatWidth::F64)) => {
                self.out.push(0x44);
                self.out.extend_from_slice(&v.to_le_bytes());
            }
            (SsaConst::Bool(v), Type::Bool) => int_const(self.out, I32, i64::from(*v)),
            (SsaConst::Char(v), Type::Char) => int_const(self.out, I32, i64::from(u32::from(*v))),
            (SsaConst::String(text), Type::String) => {
                let global = self.globals.literal(text, self.types)?;
                self.out.push(0x23); // global.get
                self.reloc_index(RelocKind::Global, global);
            }
            (SsaConst::BigInt(value), Type::BigInt) => {
                let global = self.globals.bigint_literal(value, self.types)?;
                self.out.push(0x23); // global.get
                self.reloc_index(RelocKind::Global, global);
            }
            (SsaConst::Unit, Type::Unit) => {}
            (SsaConst::NullRef, _) => { self.types.repr(ty)?; } // lowered at the use site
            _ => return Err(format!("unsupported {} constant with result type {ty:?}", const_name(c))),
        }
        Ok(())
    }

    fn normalized_const(&mut self, width: IntWidth, value: i64) {
        let value = match width {
            IntWidth::I8 => i64::from(value as i8),
            IntWidth::I16 => i64::from(value as i16),
            IntWidth::U8 => i64::from(value as u8),
            IntWidth::U16 => i64::from(value as u16),
            _ => value,
        };
        int_const(self.out, int_repr(width), value);
    }

    fn normalize(&mut self, width: IntWidth) {
        match width {
            IntWidth::I8 => self.out.push(0xc0), // i32.extend8_s
            IntWidth::I16 => self.out.push(0xc1), // i32.extend16_s
            IntWidth::U8 | IntWidth::U16 => {
                int_const(self.out, I32, (1 << width.bits()) - 1);
                self.out.push(0x71); // i32.and
            }
            _ => {}
        }
    }

    fn trap_if(&mut self) {
        self.out.extend([0x04, EMPTY, UNREACHABLE, END]);
    }

    fn invalid_char(&mut self, v: ValueId) -> Result<()> {
        self.get(v)?;
        int_const(self.out, I32, 0x10ffff);
        self.out.push(0x4b); // >_u
        self.get(v)?;
        int_const(self.out, I32, 0xd800);
        self.out.push(0x6b); // sub
        int_const(self.out, I32, 0x800);
        self.out.extend([0x49, 0x72]); // <_u, or
        Ok(())
    }
}

fn returned_call(block: &flisp_ir::BasicBlock) -> Option<ValueId> {
    let Terminator::Return(value) = block.term else { return None };
    let last = block.insts.last()?;
    (last.result == value && matches!(last.op, InstOp::CallDirect { .. } | InstOp::CallIndirect { .. })).then_some(value)
}

fn write_reloc_index(out: &mut Vec<u8>, relocations: Option<&mut Vec<Reloc>>, kind: RelocKind, index: usize) {
    if let Some(relocations) = relocations {
        relocations.push(Reloc { offset: out.len(), kind, index });
        padded_index(out, index);
    } else if matches!(kind, RelocKind::TypeSigned) {
        sleb(out, index as i64);
    } else {
        uleb(out, index);
    }
}

fn default_value(out: &mut Vec<u8>, relocations: Option<&mut Vec<Reloc>>, field: WasmType) {
    match field {
        WasmType::Ref(id) | WasmType::NullableRef(id) => {
            out.push(0xd0); // ref.null
            write_reloc_index(out, relocations, RelocKind::TypeSigned, id);
        }
        WasmType::Scalar(F32) => out.extend([0x43, 0, 0, 0, 0]),
        WasmType::Scalar(F64) => out.extend([0x44, 0, 0, 0, 0, 0, 0, 0, 0]),
        WasmType::Scalar(I64) => int_const(out, I64, 0),
        WasmType::Scalar(_) => int_const(out, I32, 0),
        WasmType::Struct => unreachable!("the private environment is not a storage field"),
    }
}

fn struct_get(ty: &Type) -> u8 {
    match ty {
        Type::Int(IntWidth::I8 | IntWidth::I16) => STRUCT_GET_S,
        Type::Int(IntWidth::U8 | IntWidth::U16) => STRUCT_GET_U,
        _ => STRUCT_GET,
    }
}

fn array_element_type(ty: &Type) -> Option<(&Type, Option<u64>)> {
    match ty {
        Type::Array { elem, len } => Some((elem, Some(*len))),
        Type::Buffer(elem) | Type::FrozenBuffer(elem) | Type::ScratchSlice { elem, .. } => Some((elem, None)),
        _ => None,
    }
}

fn slice_element_type(ty: &Type) -> Option<&Type> {
    match ty {
        Type::Slice(elem) | Type::ReadSlice(elem) => Some(elem),
        _ => None,
    }
}

fn sequence_type(ty: &Type) -> bool {
    array_element_type(ty).is_some() || slice_element_type(ty).is_some()
}

fn const_name(c: &SsaConst) -> &'static str {
    match c {
        SsaConst::Unit => "Unit", SsaConst::Bool(_) => "Bool", SsaConst::Char(_) => "Char",
        SsaConst::Int(..) => "Int", SsaConst::UInt(..) => "UInt", SsaConst::Float(..) => "Float",
        SsaConst::BigInt(_) => "BigInt", SsaConst::String(_) => "String", SsaConst::Symbol(_) => "Symbol",
        SsaConst::Datum(_) => "Datum", SsaConst::Syntax(_) => "Syntax", SsaConst::FuncRef(_) => "FuncRef",
        SsaConst::NullRef => "NullRef",
    }
}

fn inst_name(op: &InstOp) -> &'static str {
    match op {
        InstOp::Const(_) => "Const", InstOp::Copy(_) => "Copy", InstOp::Intrinsic { .. } => "Intrinsic",
        InstOp::CheckedLoad { .. } => "CheckedLoad", InstOp::UncheckedLoad { .. } => "UncheckedLoad",
        InstOp::CheckedStore { .. } => "CheckedStore", InstOp::UncheckedStore { .. } => "UncheckedStore",
        InstOp::SliceDataPtr { .. } => "SliceDataPtr", InstOp::SliceLen(_) => "SliceLen",
        InstOp::AllocRecord { .. } => "AllocRecord",
        InstOp::AllocSum { .. } => "AllocSum", InstOp::LoadField { .. } => "LoadField",
        InstOp::StoreField { .. } => "StoreField", InstOp::LoadTag(_) => "LoadTag",
        InstOp::LoadVariantField { .. } => "LoadVariantField",
        InstOp::MakeClosure { .. } => "MakeClosure",
        InstOp::LoadCapture { .. } => "LoadCapture", InstOp::PatchClosureCapture { .. } => "PatchClosureCapture",
        InstOp::CallDirect { .. } => "CallDirect", InstOp::CallIndirect { .. } => "CallIndirect",
        InstOp::Box { .. } => "Box", InstOp::Expect { .. } => "Expect", InstOp::TryCast { .. } => "TryCast",
        InstOp::TryCatch { .. } => "TryCatch", InstOp::WithDelimiter { .. } => "WithDelimiter", InstOp::CallCC { .. } => "CallCC",
        InstOp::PushExtent { .. } => "PushExtent", InstOp::PopExtent => "PopExtent", InstOp::EnterScratch { .. } => "EnterScratch",
        InstOp::ExitScratch => "ExitScratch", InstOp::MakeVau { .. } => "MakeVau", InstOp::CaptureEnv { .. } => "CaptureEnv",
        InstOp::Operate { .. } => "Operate", InstOp::Select { .. } => "Select", InstOp::LoadGlobal(_) => "LoadGlobal",
        InstOp::StoreGlobal(..) => "StoreGlobal",
    }
}
