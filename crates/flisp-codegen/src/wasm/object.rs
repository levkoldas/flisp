//! Private object format. The final module uses canonical LEBs; only object
//! code uses five-byte slots, as in the WebAssembly Linking conventions.
use super::{
    CALL, END, F32, F64, I8_FIELD, I16_FIELD, I32, I64, REF_FUNC, RETURN_CALL, RETURN_CALL_REF,
    STRUCT_HEAP, WasmType, bytes, emit_never_bridge, index, sleb, uleb, uleb_size, vector_section, write_function_refs,
};
use super::types::{Composite, Field, NominalType, TypeGraph, TypeTable, absolute};
use crate::dwarf::{self, AddressSize, DebugInlineRange, DebugLine, DebugLineSequence};
use crate::linker::{LinkedImage, initializer_order};
use flisp_common::{Fingerprint, TargetTriple};
use flisp_ir::{BindingId, ExportedSymbol, FuncId, GlobalSymbol, Package, PackageDebugFunction, PackageDebugInfo};
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

pub(super) struct Object<I = BindingId, D = BindingId, C = Vec<u8>, S = String> {
    pub(super) types: TypeGraph,
    pub(super) functions: Vec<Function<I, C>>,
    pub(super) globals: Vec<GlobalEntry<I, D, S>>,
}

pub(super) enum Function<I = BindingId, C = Vec<u8>> {
    Defined { signature: usize, code: C, relocations: Vec<Reloc>, never: bool },
    Imported { signature: usize, binding: I, never: bool },
    Wrapper { signature: usize, direct: usize, params: usize },
}

impl<I, C> Function<I, C> {
    fn signature(&self) -> usize {
        match *self {
            Self::Defined { signature, .. } | Self::Imported { signature, .. } | Self::Wrapper { signature, .. } => signature,
        }
    }

    fn never(&self) -> bool {
        match *self {
            Self::Defined { never, .. } | Self::Imported { never, .. } => never,
            Self::Wrapper { .. } => false,
        }
    }
}

pub(super) enum GlobalEntry<I = BindingId, D = BindingId, S = String> {
    Defined { ty: WasmType, binding: D },
    Imported { ty: WasmType, binding: I },
    Literal { ty: WasmType, text: S },
    BigIntLiteral { ty: WasmType, sign: i32, limbs: Vec<u32> },
    DynamicType(Fingerprint),
    GcLiveBytes,
}

impl<I, D, S> GlobalEntry<I, D, S> {
    fn ty(&self) -> WasmType {
        match self {
            Self::Defined { ty, .. }
            | Self::Imported { ty, .. }
            | Self::Literal { ty, .. }
            | Self::BigIntLiteral { ty, .. } => *ty,
            Self::DynamicType(_) | Self::GcLiveBytes => WasmType::Scalar(I64),
        }
    }
}

pub(super) struct Reloc {
    pub(super) offset: usize,
    pub(super) kind: RelocKind,
    pub(super) index: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum RelocKind {
    Function,
    Global,
    TypeUnsigned,
    TypeSigned,
    NeverTail,
    FuncRef,
    NeverCallRef,
    ExceptionTag,
    PlatformExchange,
    PlatformIdHash,
}

pub(super) fn padded_index(out: &mut Vec<u8>, index: usize) {
    debug_assert!(u32::try_from(index).is_ok());
    for shift in [0, 7, 14, 21] {
        out.push(((index >> shift) as u8 & 0x7f) | 0x80);
    }
    out.push((index >> 28) as u8);
}

pub struct WasmObject {
    pub(super) fragment: Object,
    pub(super) functions: HashMap<FuncId, u32>,
    pub(super) globals: HashMap<BindingId, u32>,
    pub(super) initializer: Option<u32>,
    pub(super) debug: PackageDebugInfo,
}

impl WasmObject {
    pub fn function_index(&self, id: FuncId) -> Option<u32> { self.functions.get(&id).copied() }
    pub fn global_index(&self, id: BindingId) -> Option<u32> { self.globals.get(&id).copied() }
    pub fn initializer(&self) -> Option<u32> { self.initializer }
    pub fn debug_info(&self) -> &PackageDebugInfo { &self.debug }

    pub fn imported_functions(&self) -> impl Iterator<Item = BindingId> + '_ {
        self.fragment.functions.iter().filter_map(|f| match *f {
            Function::Imported { binding, .. } => Some(binding),
            _ => None,
        })
    }

    pub fn imported_globals(&self) -> impl Iterator<Item = BindingId> + '_ {
        self.fragment.globals.iter().filter_map(|g| match *g {
            GlobalEntry::Imported { binding, .. } => Some(binding),
            _ => None,
        })
    }

    /// Bind object-local references to the package import/export tables by
    /// index. No source-level binding IDs are written to the package.
    pub fn encode(
        self, function_imports: &HashMap<BindingId, u32>, global_imports: &HashMap<BindingId, u32>,
        public_globals: &HashMap<BindingId, u32>,
    ) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let TypeGraph { slots, groups } = self.fragment.types;
        put(&mut out, slots.len())?;
        let mut slots = slots.into_iter();
        for group in groups {
            if group.len() > 1 {
                out.push(0x4e);
                put(&mut out, group.len())?;
            }
            for ty in slots.by_ref().take(group.len()).map(Option::unwrap) {
                match ty {
                    Composite::Function { params, result } => {
                        out.push(0);
                        put(&mut out, params.len())?;
                        for param in params { put_type(&mut out, param)?; }
                        put_optional_type(&mut out, result)?;
                    }
                    Composite::Array(field) => { out.push(1); put_type(&mut out, field)?; }
                    Composite::Cell(field) => { out.push(2); put_optional_type(&mut out, field)?; }
                    Composite::View(owner) => { out.push(3); put(&mut out, owner)?; }
                    Composite::Nominal(ty) => {
                        out.push(4);
                        out.extend_from_slice(&ty.identity.0);
                        out.extend_from_slice(&ty.contract.0);
                        put_fields(&mut out, &ty.fields)?;
                    }
                    Composite::Callable(signature) => { out.push(5); put(&mut out, signature)?; }
                    Composite::Closure { parent, captures, .. } => {
                        out.push(6);
                        put(&mut out, parent)?;
                        put_fields(&mut out, &captures)?;
                    }
                    Composite::AnyBox => out.push(7),
                    Composite::BigInt(limbs) => { out.push(8); put(&mut out, limbs)?; }
                }
            }
        }
        put(&mut out, self.fragment.functions.len())?;
        for func in self.fragment.functions {
            put(&mut out, func.signature())?;
            match func {
                Function::Defined { code, relocations, never, .. } => {
                    out.push(u8::from(never) << 1);
                    put(&mut out, code.len())?;
                    out.extend(code);
                    put(&mut out, relocations.len())?;
                    for reloc in relocations {
                        put(&mut out, reloc.offset)?;
                        out.push(reloc.kind as u8);
                    }
                }
                Function::Wrapper { direct, .. } => {
                    out.push(4);
                    put(&mut out, direct)?;
                }
                Function::Imported { binding, never, .. } => {
                    out.push(1 | (u8::from(never) << 1));
                    let import = function_imports.get(&binding).ok_or("missing Wasm function import")?;
                    out.extend_from_slice(&import.to_le_bytes());
                }
            }
        }
        put(&mut out, self.fragment.globals.len())?;
        for global in self.fragment.globals {
            match global {
                GlobalEntry::Defined { ty, binding } => {
                    put_type(&mut out, ty)?;
                    match public_globals.get(&binding) {
                        None => out.push(0),
                        Some(export) => { out.push(1); out.extend_from_slice(&export.to_le_bytes()); }
                    }
                }
                GlobalEntry::Imported { ty, binding } => {
                    put_type(&mut out, ty)?;
                    out.push(2);
                    let import = global_imports.get(&binding).ok_or("missing Wasm global import")?;
                    out.extend_from_slice(&import.to_le_bytes());
                }
                GlobalEntry::Literal { ty, text } => {
                    put_type(&mut out, ty)?;
                    out.push(3);
                    put(&mut out, text.len())?;
                    out.extend(text.into_bytes());
                }
                GlobalEntry::DynamicType(contract) => {
                    put_type(&mut out, WasmType::Scalar(I64))?;
                    out.push(4);
                    out.extend_from_slice(&contract.0);
                }
                GlobalEntry::BigIntLiteral { ty, sign, limbs } => {
                    put_type(&mut out, ty)?;
                    out.push(5);
                    out.push(u8::from(sign != 0));
                    put(&mut out, limbs.len())?;
                    for limb in limbs {
                        out.extend_from_slice(&limb.to_le_bytes());
                    }
                }
                GlobalEntry::GcLiveBytes => {
                    put_type(&mut out, WasmType::Scalar(I64))?;
                    out.push(6);
                }
            }
        }
        Ok(out)
    }
}

fn put(out: &mut Vec<u8>, n: usize) -> Result<(), String> {
    out.extend_from_slice(&u32::try_from(n).map_err(|_| "Wasm object exceeds its u32 index range")?.to_le_bytes());
    Ok(())
}

fn put_type(out: &mut Vec<u8>, ty: WasmType) -> Result<(), String> {
    match ty {
        WasmType::Scalar(tag) => out.push(tag),
        WasmType::Struct => out.push(STRUCT_HEAP),
        WasmType::Ref(i) => { out.push(0x64); put(out, i)?; }
        WasmType::NullableRef(i) => { out.push(0x63); put(out, i)?; }
    }
    Ok(())
}

fn put_optional_type(out: &mut Vec<u8>, ty: Option<WasmType>) -> Result<(), String> {
    if let Some(ty) = ty { put_type(out, ty)?; } else { out.push(0); }
    Ok(())
}

fn put_fields(out: &mut Vec<u8>, fields: &[Field]) -> Result<(), String> {
    put(out, fields.len())?;
    for field in fields {
        out.push(u8::from(field.mutable) | (u8::from(field.nullable) << 1));
        put_type(out, field.ty)?;
    }
    Ok(())
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (head, tail) = self.0.split_at_checked(n).ok_or("truncated Wasm object")?;
        self.0 = tail;
        Ok(head)
    }
    fn tag(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn number(&mut self) -> Result<usize, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn count(&mut self, min_width: usize) -> Result<usize, String> {
        let count = self.number()?;
        if count > self.0.len() / min_width { return Err("invalid Wasm object table length".into()); }
        Ok(count)
    }
    fn ty(&mut self, type_limit: usize, field: bool) -> Result<WasmType, String> {
        let tag = self.tag()?;
        self.tagged_type(tag, type_limit, field)
    }
    fn optional_type(&mut self, type_limit: usize, field: bool) -> Result<Option<WasmType>, String> {
        match self.tag()? {
            0 => Ok(None),
            tag => self.tagged_type(tag, type_limit, field).map(Some),
        }
    }
    fn tagged_type(&mut self, tag: u8, type_limit: usize, field: bool) -> Result<WasmType, String> {
        match tag {
            I32 | I64 | F32 | F64 => Ok(WasmType::Scalar(tag)),
            I8_FIELD | I16_FIELD if field => Ok(WasmType::Scalar(tag)),
            0x63 if !field => {
                let i = self.number()?;
                if i >= type_limit { return Err("invalid Wasm heap type reference".into()); }
                Ok(WasmType::NullableRef(i))
            }
            0x64 => {
                let i = self.number()?;
                if i >= type_limit { return Err("invalid Wasm heap type reference".into()); }
                Ok(WasmType::Ref(i))
            }
            _ => Err("invalid Wasm value type".into()),
        }
    }

    fn fields(&mut self, limit: usize) -> Result<Vec<Field>, String> {
        let count = self.count(2)?;
        let mut fields = Vec::with_capacity(count);
        for _ in 0..count {
            let flags = self.tag()?;
            let ty = self.ty(limit, true)?;
            let nullable = flags & 2 != 0;
            if flags > 3 || nullable && !matches!(ty, WasmType::Ref(_)) {
                return Err("invalid Wasm struct field flags".into());
            }
            fields.push(Field { ty, mutable: flags & 1 != 0, nullable });
        }
        Ok(fields)
    }
}

type Decoded<'a> = Object<usize, Option<usize>, &'a [u8], &'a str>;

fn decode(data: &[u8]) -> Result<Decoded<'_>, String> {
    let mut reader = Reader(data);
    let count = reader.count(2)?;
    let mut slots = Vec::with_capacity(count);
    let mut groups = Vec::new();
    while slots.len() < count {
        let first = slots.len();
        let mut tag = reader.tag()?;
        let width = if tag == 0x4e {
            let width = reader.count(2)?;
            if width < 2 || width > count - first { return Err("invalid Wasm recursive group size".into()); }
            tag = reader.tag()?;
            width
        } else {
            1
        };
        let end = first + width;
        for i in first..end {
            if i != first { tag = reader.tag()?; }
            let ty = match tag {
                0 => {
                    let count = reader.count(1)?;
                    let mut params = Vec::with_capacity(count);
                    for param in 0..count {
                        let tag = reader.tag()?;
                        params.push(if param == 0 && tag == STRUCT_HEAP {
                            WasmType::Struct
                        } else {
                            reader.tagged_type(tag, end, false)?
                        });
                    }
                    let result = reader.optional_type(end, false)?;
                    Composite::Function { params, result }
                }
                1 => Composite::Array(reader.ty(end, true)?),
                2 => Composite::Cell(reader.optional_type(end, true)?),
                3 => {
                    let owner = reader.number()?;
                    if owner >= end { return Err("invalid Wasm slice backing array type".into()); }
                    Composite::View(owner)
                }
                4 => {
                    let identity = Fingerprint(reader.take(32)?.try_into().unwrap());
                    let contract = Fingerprint(reader.take(32)?.try_into().unwrap());
                    let fields = reader.fields(end)?;
                    Composite::Nominal(Box::new(NominalType { identity, contract, fields }))
                }
                5 => {
                    let signature = reader.number()?;
                    if signature >= end { return Err("invalid Wasm callable signature index".into()); }
                    Composite::Callable(signature)
                }
                6 => {
                    let parent = reader.number()?;
                    let Some(Some(Composite::Callable(signature))) = slots.get(parent).filter(|_| parent < first) else {
                        return Err("invalid Wasm closure parent".into());
                    };
                    Composite::Closure { parent, signature: *signature, captures: reader.fields(end)? }
                }
                7 => Composite::AnyBox,
                8 => {
                    let limbs = reader.number()?;
                    if limbs >= end { return Err("invalid Wasm BigInt limbs array type".into()); }
                    Composite::BigInt(limbs)
                }
                _ => return Err("invalid Wasm composite type".into()),
            };
            slots.push(Some(ty));
        }
        groups.push(first..end);
    }
    for ty in slots.iter().flatten() {
        if let Composite::View(owner) = ty && !matches!(slots[*owner], Some(Composite::Array(_))) {
            return Err("invalid Wasm slice backing array type".into());
        }
        if let Composite::Callable(signature) = ty && !matches!(
            &slots[*signature], Some(Composite::Function { params, .. }) if params.first() == Some(&WasmType::Struct)
        ) {
            return Err("invalid Wasm callable signature".into());
        }
    }
    let count = reader.count(9)?;
    let mut functions = Vec::with_capacity(count);
    for _ in 0..count {
        let signature = reader.number()?;
        let Some(Some(Composite::Function { params, result })) = slots.get(signature) else {
            return Err("invalid Wasm function signature index".into());
        };
        let flags = reader.tag()?;
        if flags == 4 {
            let direct = reader.number()?;
            functions.push(Function::Wrapper { signature, direct, params: params.len() });
            continue;
        }
        let never = flags & 2 != 0;
        if flags > 3 || (never && result.is_some()) {
            return Err("invalid Wasm function flags".into());
        }
        let function = if flags & 1 == 0 {
            let size = reader.number()?;
            let code = reader.take(size)?;
            if code.len() < 2 || code.last() != Some(&END) { return Err("invalid Wasm function body".into()); }
            let count = reader.count(5)?;
            let mut relocations = Vec::with_capacity(count);
            let mut prev_end = 0;
            for _ in 0..count {
                let offset = reader.number()?;
                let kind = match reader.tag()? {
                    0 => RelocKind::Function,
                    1 => RelocKind::Global,
                    2 => RelocKind::TypeUnsigned,
                    3 => RelocKind::TypeSigned,
                    4 if offset > 0 && code.get(offset - 1) == Some(&RETURN_CALL) => RelocKind::NeverTail,
                    5 if offset > 0 && code.get(offset - 1) == Some(&REF_FUNC) => RelocKind::FuncRef,
                    6 if offset > 0 && code.get(offset - 1) == Some(&RETURN_CALL_REF) => RelocKind::NeverCallRef,
                    7 => RelocKind::ExceptionTag,
                    8 if offset > 0 && code.get(offset - 1) == Some(&CALL) => RelocKind::PlatformExchange,
                    9 if offset > 0 && code.get(offset - 1) == Some(&CALL) => RelocKind::PlatformIdHash,
                    _ => return Err("invalid Wasm relocation kind".into()),
                };
                let slot = offset.checked_add(5).and_then(|end| code.get(offset..end))
                    .filter(|slot| offset >= prev_end && slot[..4].iter().all(|b| b & 0x80 != 0) && slot[4] <= 15)
                    .ok_or("invalid or overlapping Wasm relocation slot")?;
                prev_end = offset + 5;
                let index = slot.iter().enumerate().fold(0usize, |n, (i, &b)| n | (usize::from(b & 0x7f) << (7 * i)));
                relocations.push(Reloc { offset, kind, index });
            }
            Function::Defined { signature, code, relocations, never }
        } else {
            Function::Imported { signature, binding: reader.number()?, never }
        };
        functions.push(function);
    }
    let count = reader.count(2)?;
    let mut globals = Vec::with_capacity(count);
    for _ in 0..count {
        let ty = reader.ty(slots.len(), false)?;
        let global = match reader.tag()? {
            0 => GlobalEntry::Defined { ty, binding: None },
            1 => GlobalEntry::Defined { ty, binding: Some(reader.number()?) },
            2 => GlobalEntry::Imported { ty, binding: reader.number()? },
            3 => {
                if !matches!(ty, WasmType::Ref(heap) if matches!(slots[heap], Some(Composite::Array(WasmType::Scalar(I8_FIELD))))) {
                    return Err("invalid Wasm string literal layout".into());
                }
                let size = reader.number()?;
                let text = std::str::from_utf8(reader.take(size)?).map_err(|_| "invalid UTF-8 in Wasm string literal")?;
                GlobalEntry::Literal { ty, text }
            }
            4 if ty == WasmType::Scalar(I64) => GlobalEntry::DynamicType(Fingerprint(reader.take(32)?.try_into().unwrap())),
            5 => {
                if !matches!(ty, WasmType::Ref(heap) if matches!(slots[heap], Some(Composite::BigInt(_)))) {
                    return Err("invalid Wasm BigInt literal layout".into());
                }
                let sign = i32::from(reader.tag()? != 0);
                let count = reader.count(4)?;
                let mut limbs = Vec::with_capacity(count);
                for _ in 0..count {
                    limbs.push(u32::from_le_bytes(reader.take(4)?.try_into().unwrap()));
                }
                GlobalEntry::BigIntLiteral { ty, sign, limbs }
            }
            6 if ty == WasmType::Scalar(I64) => GlobalEntry::GcLiveBytes,
            _ => return Err("invalid Wasm global entry".into()),
        };
        globals.push(global);
    }
    for func in &functions {
        if let Function::Wrapper { signature, direct, .. } = *func {
            let Some(target @ (Function::Defined { .. } | Function::Imported { .. })) = functions.get(direct) else {
                return Err("invalid Wasm callable wrapper target".into());
            };
            let Some(Composite::Function { params, result }) = &slots[signature] else { unreachable!() };
            let Some(Composite::Function { params: args, result: ret }) = &slots[target.signature()] else { unreachable!() };
            if params.split_first() != Some((&WasmType::Struct, args.as_slice())) || result != ret {
                return Err("invalid Wasm callable wrapper signature".into());
            }
        }
        if let Function::Defined { relocations, .. } = func {
            for reloc in relocations {
                let index = reloc.index;
                let valid = match reloc.kind {
                    RelocKind::Function | RelocKind::FuncRef => index < functions.len(),
                    RelocKind::Global => index < globals.len(),
                    RelocKind::TypeUnsigned | RelocKind::TypeSigned => index < slots.len(),
                    RelocKind::NeverTail => functions.get(index).is_some_and(Function::never),
                    RelocKind::NeverCallRef => matches!(slots.get(index),
                        Some(Some(Composite::Function { params, result: None })) if params.first() == Some(&WasmType::Struct)),
                    RelocKind::ExceptionTag => matches!(
                        slots.get(index),
                        Some(Some(Composite::Function { params, result: None }))
                            if matches!(params.as_slice(), [WasmType::Ref(i)] if matches!(slots[*i], Some(Composite::AnyBox)))
                    ),
                    RelocKind::PlatformExchange => index == 0,
                    RelocKind::PlatformIdHash => index == 1,
                };
                if !valid { return Err("invalid Wasm relocation target".into()); }
            }
        }
    }
    if !reader.0.is_empty() { return Err("trailing bytes in Wasm object".into()); }
    Ok(Object { types: TypeGraph { slots, groups }, functions, globals })
}

/// Private code and relocation counts for `flisp inspect`.
pub struct WasmObjectInfo {
    pub types: usize,
    pub definitions: usize,
    pub globals: usize,
    pub relocations: usize,
}

pub fn inspect_wasm_object(payload: &[u8]) -> Result<WasmObjectInfo, String> {
    let object = decode(payload)?;
    let mut info = WasmObjectInfo { types: object.types.slots.len(), definitions: 0, globals: 0, relocations: 0 };
    for function in object.functions {
        match function {
            Function::Defined { relocations, .. } => {
                info.definitions += 1;
                info.relocations += relocations.len();
            }
            Function::Wrapper { .. } => info.definitions += 1,
            Function::Imported { .. } => {}
        }
    }
    info.globals = object.globals.iter().filter(|g| matches!(g, GlobalEntry::Defined { .. })).count();
    Ok(info)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind { Function(usize, bool), Global(WasmType) }

#[derive(Clone, Copy)]
enum Export<'a> { Function(&'a ExportedSymbol), Global(&'a GlobalSymbol) }

impl Export<'_> {
    fn signature(self) -> Fingerprint {
        match self {
            Self::Function(f) => f.linkage_signature(),
            Self::Global(g) => GlobalSymbol::linkage_signature(&g.type_sig, g.type_contract),
        }
    }
}

#[derive(Clone, Copy)]
struct LinkedExport<'a> {
    source: Export<'a>,
    kind: Kind,
    index: usize,
}

struct Module<'a> {
    functions: Vec<Function<usize, &'a [u8]>>,
    globals: Vec<GlobalEntry<usize, Option<usize>, &'a str>>,
    type_indices: Vec<usize>,
    exports: HashMap<&'a str, LinkedExport<'a>>,
}

fn remap(ty: WasmType, indices: &[usize]) -> WasmType {
    match ty {
        WasmType::Scalar(_) | WasmType::Struct => ty,
        WasmType::Ref(i) => WasmType::Ref(indices[i]),
        WasmType::NullableRef(i) => WasmType::NullableRef(indices[i]),
    }
}

type ResolvedSymbols = (Vec<usize>, Vec<usize>);

struct LinkGraph<'a, 'p> {
    packages: &'a [&'p Package],
    modules: &'a [Module<'p>],
    module_ids: &'a HashMap<&'p str, usize>,
    definitions: &'a [(usize, usize)],
}

impl LinkGraph<'_, '_> {
    fn resolve(&self, from: usize, symbol: usize, kind: Kind) -> Result<(usize, usize), String> {
        let pkg = self.packages[from];
        let imp = pkg.imports.get(symbol).ok_or_else(|| format!("invalid import index {symbol} in `{}`", pkg.name))?;
        let qualified = || format!("`{}::{}` referenced from package `{}`", imp.module, imp.name, pkg.name);
        let (owner, exp) = self.module_ids.get(imp.module.as_str()).and_then(|&id| {
            Some((id, self.modules[id].exports.get(imp.name.as_str())?))
        }).ok_or_else(|| format!("unresolved symbol {}", qualified()))?;
        if exp.source.signature() != imp.signature || exp.kind != kind {
            return Err(format!("incompatible signature for {}", qualified()));
        }
        Ok((owner, exp.index))
    }

    fn initializer(&self, id: usize, init_type: Option<usize>, resolved: &[ResolvedSymbols]) -> Result<Option<usize>, String> {
        let pkg = self.packages[id];
        let module = &self.modules[id];
        let Some(i) = pkg.data.initializer.map(|i| i as usize) else { return Ok(None); };
        match module.functions.get(i) {
            Some(Function::Defined { signature, .. }) if Some(module.type_indices[*signature]) == init_type => Ok(Some(resolved[id].0[i])),
            _ => Err(format!("invalid initializer in Wasm package `{}`", pkg.name)),
        }
    }
}

struct Reachable {
    functions: Vec<bool>,
    globals: Vec<bool>,
    layouts: LiveTypes,
    imports: Vec<Vec<bool>>,
    uses_platform: bool,
}

struct LiveTypes {
    source: TypeGraph,
    group_of: Vec<usize>,
    indices: Vec<usize>,
    types: TypeTable,
    stack: Vec<(usize, usize, usize)>,
}

impl LiveTypes {
    fn new(all: TypeTable) -> Self {
        let source = all.into_graph();
        let indices = vec![usize::MAX; source.slots.len()];
        let mut group_of = vec![0; source.slots.len()];
        for (group, range) in source.groups.iter().enumerate() {
            group_of[range.clone()].fill(group);
        }
        Self { source, group_of, indices, types: TypeTable::default(), stack: Vec::new() }
    }

    // Number groups as live code first reaches them, visiting dependencies
    // before the referring group. A relocation to one member keeps the whole
    // group, even when other members never occur directly in an instruction.
    fn mark(&mut self, root: usize) {
        if self.indices[root] != usize::MAX { return; }
        let group = self.group_of[root];
        self.stack.push((group, self.source.groups[group].start, 0));
        while let Some((group, member, field)) = self.stack.last_mut() {
            if *member == self.source.groups[*group].end {
                let group = *group;
                self.stack.pop();
                self.source.intern_group(group, &mut self.indices, &mut self.types);
                continue;
            }
            let ty = self.source.slots[*member].as_ref().expect("unmapped type exists");
            if let Some(child) = ty.child(*field) {
                *field += 1;
                if let WasmType::Ref(index) | WasmType::NullableRef(index) = child && self.indices[index] == usize::MAX {
                    let dependency = self.group_of[index];
                    if dependency != *group {
                        self.stack.push((dependency, self.source.groups[dependency].start, 0));
                    }
                }
            } else {
                *member += 1;
                *field = 0;
            }
        }
    }
}

impl Reachable {
    // WebAssembly section GC: the selected entry and the startup functions
    // are roots; each body contributes its symbolic relocation edges once.
    // https://lld.llvm.org/WebAssembly.html
    fn scan(
        entry_module: usize, entry: usize, extra_roots: &[(usize, usize)], init_type: Option<usize>, graph: &LinkGraph<'_, '_>,
        resolved: &mut [ResolvedSymbols], global_count: usize, types: TypeTable,
    ) -> Result<Self, String> {
        let mut live = Self {
            functions: vec![false; graph.definitions.len()], globals: vec![false; global_count],
            layouts: LiveTypes::new(types),
            imports: graph.packages.iter().map(|pkg| vec![false; pkg.imports.len()]).collect(),
            uses_platform: false,
        };
        let mut pending = Vec::new();
        let mark_function = |functions: &mut [bool], pending: &mut Vec<usize>, i| {
            if !std::mem::replace(&mut functions[i], true) { pending.push(i); }
        };
        mark_function(&mut live.functions, &mut pending, entry);
        let mut pending_packages = vec![entry_module];
        let mut seen = vec![false; graph.packages.len()];
        seen[entry_module] = true;
        for &(root_mod, root_fn) in extra_roots {
            mark_function(&mut live.functions, &mut pending, root_fn);
            if !std::mem::replace(&mut seen[root_mod], true) {
                pending_packages.push(root_mod);
            }
        }
        loop {
            while let Some(id) = pending_packages.pop() {
                let pkg = graph.packages[id];
                if let Some(init) = graph.initializer(id, init_type, resolved)? {
                    mark_function(&mut live.functions, &mut pending, init);
                }
                for dependency in &pkg.data.runtime_dependencies {
                    if let Some(&id) = graph.module_ids.get(dependency.module.as_str()) {
                        if !std::mem::replace(&mut seen[id], true) { pending_packages.push(id); }
                    } else if dependency.initialization_required {
                        return Err(format!("missing initializer package `{}` required by `{}`", dependency.module, pkg.name));
                    }
                }
            }
            let Some(i) = pending.pop() else { break; };
            let (module_index, local) = graph.definitions[i];
            let module = &graph.modules[module_index];
            let (functions, globals) = &mut resolved[module_index];
            let mut resolve = |binding, kind| {
                let (owner, index) = graph.resolve(module_index, binding, kind)?;
                live.imports[module_index][binding] = true;
                if !std::mem::replace(&mut seen[owner], true) { pending_packages.push(owner); }
                Ok::<_, String>(index)
            };
            let function = &module.functions[local];
            live.layouts.mark(module.type_indices[function.signature()]);
            let edge;
            let relocations = match function {
                Function::Defined { relocations, .. } => relocations.as_slice(),
                Function::Wrapper { direct, .. } => {
                    edge = Reloc { offset: 0, kind: RelocKind::Function, index: *direct };
                    std::slice::from_ref(&edge)
                }
                Function::Imported { .. } => unreachable!(),
            };
            for reloc in relocations {
                match reloc.kind {
                    RelocKind::Function | RelocKind::NeverTail | RelocKind::FuncRef => {
                        let target = &mut functions[reloc.index];
                        if *target == usize::MAX
                            && let Function::Imported { signature, binding, never } = module.functions[reloc.index]
                        {
                            *target = resolve(binding, Kind::Function(module.type_indices[signature], never))?;
                        }
                        mark_function(&mut live.functions, &mut pending, *target);
                    }
                    RelocKind::Global => {
                        let target = &mut globals[reloc.index];
                        if *target == usize::MAX
                            && let GlobalEntry::Imported { ty, binding } = module.globals[reloc.index]
                        {
                            *target = resolve(binding, Kind::Global(remap(ty, &module.type_indices)))?;
                        }
                        let index = *target;
                        if !std::mem::replace(&mut live.globals[index], true) {
                            let ty = module.globals[reloc.index].ty();
                            if let WasmType::Ref(index) | WasmType::NullableRef(index) = ty { live.layouts.mark(module.type_indices[index]); }
                        }
                    }
                    RelocKind::TypeUnsigned | RelocKind::TypeSigned | RelocKind::NeverCallRef | RelocKind::ExceptionTag =>
                        live.layouts.mark(module.type_indices[reloc.index]),
                    RelocKind::PlatformExchange | RelocKind::PlatformIdHash => {
                        live.uses_platform = true;
                    }
                }
            }
        }
        Ok(live)
    }
}

fn compact_indices(live: &[bool]) -> (Vec<usize>, usize) {
    let mut count = 0;
    let indices = live.iter().map(|&keep| {
        if !keep { return usize::MAX; }
        let i = count;
        count += 1;
        i
    }).collect();
    (indices, count)
}

pub(crate) fn link(
    packages: &[&Package], module_ids: &HashMap<&str, usize>,
    (entry_module, entry): (usize, &ExportedSymbol),
) -> Result<LinkedImage, String> {
    let mut modules = Vec::with_capacity(packages.len());
    let mut types = TypeTable::default();
    let mut definitions = Vec::new();
    let mut resolved = Vec::with_capacity(packages.len());
    let mut global_count = 0;
    let mut dynamic_globals = HashMap::new();
    let mut gc_live_bytes_global: Option<usize> = None;
    let mut shared_rt_globals = HashMap::<&str, (usize, WasmType)>::new();
    for (module_index, &pkg) in packages.iter().enumerate() {
        if !pkg.descriptors.is_empty() || !pkg.stack_maps.is_empty()
            || !pkg.relocations.is_empty() || !pkg.data.relocations.is_empty()
        {
            return Err(format!("unexpected machine-code metadata in Wasm package `{}`", pkg.name));
        }
        let Object { types: mut local_types, functions, globals } = decode(&pkg.native_code)
            .map_err(|e| format!("package `{}`: {e}", pkg.name))?;
        let mut type_indices = vec![usize::MAX; local_types.slots.len()];
        for group in 0..local_types.groups.len() {
            local_types.intern_group(group, &mut type_indices, &mut types);
        }
        let function_indices: Vec<_> = functions.iter().enumerate().map(|(local, function)| match function {
            Function::Defined { .. } | Function::Wrapper { .. } => {
                let index = definitions.len();
                definitions.push((module_index, local));
                index
            }
            Function::Imported { .. } => usize::MAX,
        }).collect();
        let mut exports = HashMap::with_capacity(pkg.exports.len() + pkg.data.globals.len());
        let duplicate = |name| format!("duplicate export `{}::{name}`", pkg.name);
        for exp in &pkg.exports {
            let i = exp.code_offset as usize;
            let Some(Function::Defined { signature, never, .. }) = functions.get(i) else {
                return Err(format!("invalid function export `{}::{}`", pkg.name, exp.name));
            };
            let desc = LinkedExport {
                source: Export::Function(exp), kind: Kind::Function(type_indices[*signature], *never),
                index: function_indices[i],
            };
            if exports.insert(exp.name.as_str(), desc).is_some() { return Err(duplicate(&exp.name)); }
        }
        let mut global_indices = Vec::with_capacity(globals.len());
        let mut exported_globals = 0;
        for global in &globals {
            match *global {
                GlobalEntry::Defined { ty, binding } => {
                    if let Some(slot) = binding {
                        let exp = pkg.data.globals.get(slot)
                            .ok_or_else(|| format!("invalid global export index {slot} in package `{}`", pkg.name))?;
                        if exp.exported {
                            let i = global_count;
                            global_count += 1;
                            global_indices.push(i);
                            let desc = LinkedExport { source: Export::Global(exp), kind: Kind::Global(remap(ty, &type_indices)), index: i };
                            if exports.insert(exp.name.as_str(), desc).is_some() { return Err(duplicate(&exp.name)); }
                        } else if crate::linker::is_shared_runtime_global(&exp.name) {
                            let remapped_ty = remap(ty, &type_indices);
                            let i = match shared_rt_globals.entry(exp.name.as_str()) {
                                std::collections::hash_map::Entry::Occupied(entry) => {
                                    let &(idx, prev_ty) = entry.get();
                                    if prev_ty != remapped_ty {
                                        return Err(format!(
                                            "conflicting Wasm type for shared runtime global `{}` in package `{}`",
                                            exp.name, pkg.name
                                        ));
                                    }
                                    idx
                                }
                                std::collections::hash_map::Entry::Vacant(entry) => {
                                    let idx = global_count;
                                    global_count += 1;
                                    entry.insert((idx, remapped_ty));
                                    idx
                                }
                            };
                            global_indices.push(i);
                        } else {
                            return Err(format!("invalid global export index {slot} in package `{}`", pkg.name));
                        }
                        exported_globals += 1;
                    } else {
                        let i = global_count;
                        global_count += 1;
                        global_indices.push(i);
                    }
                }
                GlobalEntry::Literal { .. } | GlobalEntry::BigIntLiteral { .. } => {
                    global_indices.push(global_count);
                    global_count += 1;
                }
                GlobalEntry::DynamicType(contract) => {
                    global_indices.push(*dynamic_globals.entry(contract).or_insert_with(|| {
                        let i = global_count;
                        global_count += 1;
                        i
                    }));
                }
                GlobalEntry::GcLiveBytes => {
                    global_indices.push(*gc_live_bytes_global.get_or_insert_with(|| {
                        let i = global_count;
                        global_count += 1;
                        i
                    }));
                }
                GlobalEntry::Imported { .. } => global_indices.push(usize::MAX),
            }
        }
        if exported_globals != pkg.data.globals.len() {
            return Err(format!("unbound global export in Wasm package `{}`", pkg.name));
        }
        modules.push(Module { functions, globals, type_indices, exports });
        resolved.push((function_indices, global_indices));
    }
    let entry = resolved[entry_module].0[entry.code_offset as usize];
    let mut worker_entries: Vec<(usize, usize)> = modules
        .iter()
        .enumerate()
        .filter_map(|(mi, m)| {
            m.exports.get("__flisp_worker_entry").and_then(|exp| {
                matches!(exp.kind, Kind::Function(..)).then_some((mi, exp.index))
            })
        })
        .collect();
    worker_entries.sort_by(|&(a, _), &(b, _)| packages[a].name.cmp(&packages[b].name));
    if worker_entries.len() > 1 {
        let mut seen_tags = HashMap::<u32, &str>::with_capacity(worker_entries.len());
        for &(mi, _) in &worker_entries {
            let tag = flisp_ir::wasm_worker_pkg_tag(&packages[mi].name);
            if let Some(prev) = seen_tags.insert(tag, packages[mi].name.as_str()) {
                return Err(format!(
                    "Wasm worker namespace tag collision between packages `{prev}` and `{}`",
                    packages[mi].name
                ));
            }
        }
    }
    let mut eval_host_cbs: Vec<(usize, usize)> = modules
        .iter()
        .enumerate()
        .filter_map(|(mi, m)| {
            m.exports.get("__flisp_eval_host_cb").and_then(|exp| {
                matches!(exp.kind, Kind::Function(..)).then_some((mi, exp.index))
            })
        })
        .collect();
    eval_host_cbs.sort_by(|&(a, _), &(b, _)| packages[a].name.cmp(&packages[b].name));
    if eval_host_cbs.len() > 1 {
        let mut seen_tags = HashMap::<u32, &str>::with_capacity(eval_host_cbs.len());
        for &(mi, _) in &eval_host_cbs {
            let tag = flisp_ir::wasm_worker_pkg_tag(&packages[mi].name);
            if let Some(prev) = seen_tags.insert(tag, packages[mi].name.as_str()) {
                return Err(format!(
                    "Wasm eval host-callback namespace tag collision between packages `{prev}` and `{}`",
                    packages[mi].name
                ));
            }
        }
    }
    let mut extra_roots = Vec::with_capacity(worker_entries.len() + eval_host_cbs.len());
    extra_roots.extend(worker_entries.iter().copied());
    extra_roots.extend(eval_host_cbs.iter().copied());

    let init_type = types.ids.get(&Composite::Function { params: Vec::new(), result: None }).copied();
    let graph = LinkGraph { packages, modules: &modules, module_ids, definitions: &definitions };
    let live = Reachable::scan(entry_module, entry, &extra_roots, init_type, &graph, &mut resolved, global_count, types)?;
    let startup = initializer_order(entry_module, packages, module_ids, |id, i| live.imports[id][i], |_| {})?;
    let initializers = startup.into_iter().map(|id| {
        let i = packages[id].data.initializer.unwrap() as usize;
        resolved[id].0[i]
    }).collect::<Vec<_>>();
    let (global_indices, global_count) = compact_indices(&live.globals);
    let mut wrappers = HashMap::new();
    let mut function_indices = Vec::with_capacity(definitions.len());
    let mut next_function = 0;
    definitions.retain(|&(module, local)| {
        let mut index = usize::MAX;
        if live.functions[function_indices.len()] {
            index = match modules[module].functions[local] {
                Function::Wrapper { direct, signature, .. } => {
                    let key = (resolved[module].0[direct], modules[module].type_indices[signature]);
                    *wrappers.entry(key).or_insert(next_function)
                }
                _ => next_function,
            };
        }
        function_indices.push(index);
        let keep = index == next_function;
        next_function += usize::from(keep);
        keep
    });
    let LiveTypes { mut types, indices: type_indices, .. } = live.layouts;
    let init_type = init_type.map(|i| type_indices[i]);
    let mut signatures = Vec::new();
    let mut global_code = Vec::new();
    let mut literal_init = Vec::new();
    let mut data = super::LiteralData::default();
    let mut written = 0;
    for (module, (_, globals)) in modules.iter().zip(&resolved) {
        for (i, global) in module.globals.iter().enumerate() {
            if matches!(global, GlobalEntry::Imported { .. }) { continue; }
            let dst = global_indices[globals[i]];
            if dst == usize::MAX || dst < written { continue; }
            debug_assert_eq!(dst, written);
            written += 1;
            let ty = remap(remap(global.ty(), &module.type_indices), &type_indices);
            if matches!(global, GlobalEntry::DynamicType(_)) {
                super::write_dynamic_type(&mut global_code, dst + 1);
            } else {
                super::write_global(&mut global_code, ty);
            }
            if let GlobalEntry::Literal { text, .. } = global {
                let WasmType::Ref(heap) = ty else { unreachable!("validated string layout") };
                data.initialize(&mut literal_init, heap, text, dst);
            } else if let GlobalEntry::BigIntLiteral { sign, limbs, .. } = global {
                let WasmType::Ref(heap) = ty else { unreachable!("validated BigInt layout") };
                let Some(Composite::BigInt(limbs_heap)) = types.ids.iter().find_map(|(c, &id)| (id == heap).then_some(c)) else {
                    unreachable!("validated BigInt composite")
                };
                data.initialize_bigint(&mut literal_init, heap, *limbs_heap, *sign, limbs, dst);
            }
        }
    }
    let mut code = Vec::new();
    let mut body = Vec::new();
    let mut resolved_relocs = 0;
    let mut references = BTreeSet::new();
    let mut exception = None;
    let func_base = if live.uses_platform { 2 } else { 0 };
    let platform_import_sigs = live.uses_platform.then(|| {
        let exchange_sig = types.intern(Composite::Function {
            params: vec![WasmType::Scalar(I32), WasmType::Scalar(I64), WasmType::Scalar(I32), WasmType::Scalar(I32)],
            result: Some(WasmType::Scalar(I64)),
        });
        let id_hash_sig = types.intern(Composite::Function {
            params: vec![WasmType::Scalar(super::EXTERNREF)],
            result: Some(WasmType::Scalar(I64)),
        });
        (exchange_sig, id_hash_sig)
    });
    let has_debug = packages.iter().any(|p| !p.data.debug.is_empty());
    let debug_lookup: HashMap<(usize, usize), &PackageDebugFunction> = if has_debug {
        let mut map = HashMap::new();
        for (mi, pkg) in packages.iter().enumerate() {
            for df in &pkg.data.debug.functions {
                map.insert((mi, df.start_offset as usize), df);
            }
        }
        map
    } else {
        HashMap::new()
    };
    struct RelocatedWasmDebug<'a> {
        pkg_idx: usize,
        func: &'a PackageDebugFunction,
        body_start: usize,
        body_end: usize,
        deltas: Vec<(usize, isize)>,
    }
    let mut wasm_debug_entries: Vec<RelocatedWasmDebug<'_>> = Vec::new();

    // return_call requires a compatible result type, even when the target
    // cannot return. Keep one untyped-result body in the object; specialize
    // its signature and outgoing Never tail edges in the linker. Intern a
    // variant before visiting its body so recursive calls reuse the same index.
    // https://webassembly.github.io/spec/core/valid/instructions.html
    let needs_shapes = definitions.iter().any(|&(module, local)| {
        let f = &modules[module].functions[local];
        f.never() || matches!(f, Function::Defined { relocations, .. }
            if relocations.iter().any(|r| r.kind == RelocKind::NeverCallRef))
    });
    let shapes = if needs_shapes { types.function_shapes() } else { Vec::new() };
    #[derive(Clone, Copy)]
    enum Extra {
        Direct(usize, WasmType),
        Indirect(usize, WasmType),
    }
    let base_count = definitions.len();
    let mut extras = Vec::new();
    let mut direct_variants = HashMap::new();
    let mut indirect_bridges = HashMap::new();
    let mut next = 0;
    while next < base_count + extras.len() {
        let (base, special_result) = if next < base_count {
            (next, None)
        } else {
            match extras[next - base_count] {
                Extra::Direct(base, result) => (base, Some(result)),
                Extra::Indirect(target, _) => {
                    body.clear();
                    emit_never_bridge(&mut body, target, shapes[target].unwrap().0.len());
                    bytes(&mut code, &body);
                    next += 1;
                    continue;
                }
            }
        };
        next += 1;
        let (module_index, local) = definitions[base];
        let module = &modules[module_index];
        let (functions, globals) = &resolved[module_index];
        if let Function::Wrapper { direct, signature, params } = module.functions[local] {
            let signature = type_indices[module.type_indices[signature]];
            uleb(&mut signatures, signature);
            let target = func_base + function_indices[functions[direct]];
            body.clear();
            super::emit_callable_wrapper(&mut body, target, params);
            bytes(&mut code, &body);
            continue;
        }
        let Function::Defined { signature, code: local_body, relocations, .. } = &module.functions[local] else { unreachable!() };
        let signature = type_indices[module.type_indices[*signature]];
        let result = special_result.or_else(|| {
            let (_, result, group) = shapes.get(signature).copied().flatten()?;
            result.map(|ty| match ty {
                WasmType::Ref(i) => WasmType::Ref(absolute(i, group)),
                WasmType::NullableRef(i) => WasmType::NullableRef(absolute(i, group)),
                _ => ty,
            })
        });
        if special_result.is_none() {
            uleb(&mut signatures, signature);
        }
        let mut pos = 0;
        body.clear();
        let mut deltas: Vec<(usize, isize)> = Vec::new();
        let mut delta_acc: isize = 0;
        for reloc in relocations {
            body.extend_from_slice(&local_body[pos..reloc.offset]);
            let before = body.len();
            let i = match reloc.kind {
                RelocKind::NeverTail | RelocKind::Function | RelocKind::FuncRef => function_indices[functions[reloc.index]],
                RelocKind::Global => global_indices[globals[reloc.index]],
                RelocKind::TypeUnsigned | RelocKind::TypeSigned | RelocKind::NeverCallRef => type_indices[module.type_indices[reloc.index]],
                RelocKind::ExceptionTag => {
                    exception = Some(type_indices[module.type_indices[reloc.index]]);
                    0 // one Flisp exception tag in the linked module
                }
                RelocKind::PlatformExchange => 0, // import 0: flisp.platform.exchange
                RelocKind::PlatformIdHash => 1,   // import 1: flisp.platform.id_hash
            };
            let i = if reloc.kind == RelocKind::NeverTail && let Some(result) = result {
                *direct_variants.entry((i, result)).or_insert_with(|| {
                    let index = base_count + extras.len();
                    extras.push(Extra::Direct(i, result));
                    index
                })
            } else if reloc.kind == RelocKind::NeverCallRef && let Some(result) = result {
                *body.last_mut().unwrap() = RETURN_CALL;
                *indirect_bridges.entry((i, result)).or_insert_with(|| {
                    let index = base_count + extras.len();
                    extras.push(Extra::Indirect(i, result));
                    index
                })
            } else {
                i
            };
            let final_idx = match reloc.kind {
                RelocKind::NeverTail | RelocKind::Function | RelocKind::FuncRef => func_base + i,
                RelocKind::NeverCallRef if result.is_some() => func_base + i,
                _ => i,
            };
            if reloc.kind == RelocKind::FuncRef { references.insert(final_idx); }
            if reloc.kind == RelocKind::TypeSigned { sleb(&mut body, final_idx as i64); } else { uleb(&mut body, final_idx); }
            let emitted = body.len() - before;
            delta_acc += emitted as isize - 5;
            if has_debug {
                deltas.push((reloc.offset + 5, delta_acc));
            }
            pos = reloc.offset + 5;
        }
        body.extend_from_slice(&local_body[pos..]);
        if has_debug && special_result.is_none() {
            if let Some(&df) = debug_lookup.get(&(module_index, local)) {
                let body_start = code.len() + uleb_size(body.len());
                let body_end = body_start + body.len();
                wasm_debug_entries.push(RelocatedWasmDebug {
                    pkg_idx: module_index,
                    func: df,
                    body_start,
                    body_end,
                    deltas,
                });
            }
        }
        bytes(&mut code, &body);
        resolved_relocs += relocations.len();
    }
    let mut function_count = base_count + extras.len();
    let variant_shapes: Vec<_> = extras.into_iter().map(|extra| {
        let (signature, result, env_code) = match extra {
            Extra::Direct(base, result) => {
                let (module, local) = definitions[base];
                let module = &modules[module];
                let signature = type_indices[module.type_indices[module.functions[local].signature()]];
                (signature, result, None)
            }
            Extra::Indirect(target, result) => (target, result, Some(WasmType::Ref(target))),
        };
        let (params, _, group) = shapes[signature].expect("function has a signature");
        let params = params.iter().copied().map(|ty| match ty {
            WasmType::Ref(i) => WasmType::Ref(absolute(i, group)),
            WasmType::NullableRef(i) => WasmType::NullableRef(absolute(i, group)),
            _ => ty,
        }).chain(env_code).collect();
        Composite::Function { params, result: Some(result) }
    }).collect();
    for shape in variant_shapes {
        uleb(&mut signatures, types.intern(shape));
    }
    let linked_worker_entry = match worker_entries.as_slice() {
        [] => None,
        &[(_, worker_fn)] => Some(func_base + function_indices[worker_fn]),
        many => {
            // Synthesize a unified `(param i64) (result i64)` dispatch trampoline that routes by the
            // deterministic upper-32-bit package namespace tag via tail `return_call`.
            let dispatch_sig = types.intern(Composite::Function {
                params: vec![WasmType::Scalar(I64)],
                result: Some(WasmType::Scalar(I64)),
            });
            uleb(&mut signatures, dispatch_sig);
            body.clear();
            body.push(0); // no locals
            for &(mi, worker_fn) in many {
                let tag = u64::from(flisp_ir::wasm_worker_pkg_tag(&packages[mi].name)) as i64;
                body.extend([0x20, 0x00]); // local.get 0 (site_id)
                body.extend([0x42, 0x20]); // i64.const 32
                body.push(0x88); // i64.shr_u
                body.push(0x42); // i64.const tag
                sleb(&mut body, tag);
                body.push(0x51); // i64.eq
                body.extend([0x04, 0x40]); // if (empty result)
                body.extend([0x20, 0x00]); // local.get 0 (site_id)
                index(&mut body, RETURN_CALL, func_base + function_indices[worker_fn]);
                body.push(END); // end if
            }
            body.extend([0x42, 0x00]); // i64.const 0 fallback
            body.push(END); // end func
            bytes(&mut code, &body);
            function_count += 1;
            Some(func_base + function_count - 1)
        }
    };
    let linked_eval_host_cb = match eval_host_cbs.as_slice() {
        [] => None,
        &[(_, cb_fn)] => Some(func_base + function_indices[cb_fn]),
        many => {
            // Synthesize a unified `(param i64) (result i64)` dispatch trampoline routing
            // by upper-32-bit package namespace tag via tail `return_call`.
            let dispatch_sig = types.intern(Composite::Function {
                params: vec![WasmType::Scalar(I64)],
                result: Some(WasmType::Scalar(I64)),
            });
            uleb(&mut signatures, dispatch_sig);
            body.clear();
            body.push(0); // no locals
            for &(mi, cb_fn) in many {
                let tag = u64::from(flisp_ir::wasm_worker_pkg_tag(&packages[mi].name)) as i64;
                body.extend([0x20, 0x00]); // local.get 0 (tagged idx)
                body.extend([0x42, 0x20]); // i64.const 32
                body.push(0x88); // i64.shr_u
                body.push(0x42); // i64.const tag
                sleb(&mut body, tag);
                body.push(0x51); // i64.eq
                body.extend([0x04, 0x40]); // if (empty result)
                body.extend([0x20, 0x00]); // local.get 0 (tagged idx)
                index(&mut body, RETURN_CALL, func_base + function_indices[cb_fn]);
                body.push(END); // end if
            }
            body.extend([0x42, 0x00]); // i64.const 0 fallback
            body.push(END); // end func
            bytes(&mut code, &body);
            function_count += 1;
            Some(func_base + function_count - 1)
        }
    };
    let start = match (literal_init.is_empty(), initializers.as_slice()) {
        (true, []) => None,
        (true, &[init]) => Some(func_base + function_indices[init]),
        _ => {
            let startup_type = types.intern(Composite::Function { params: Vec::new(), result: None });
            debug_assert!(init_type.is_none_or(|id| id == usize::MAX || id == startup_type));
            uleb(&mut signatures, startup_type);
            body.clear();
            body.push(0); // no locals
            body.extend(literal_init);
            for init in initializers { index(&mut body, CALL, func_base + function_indices[init]); }
            body.push(END);
            bytes(&mut code, &body);
            function_count += 1;
            Some(func_base + function_count - 1)
        }
    };

    let mut out = b"\0asm\x01\0\0\0".to_vec();
    types.into_graph().write(&mut out);
    if let Some((exchange_sig, id_hash_sig)) = platform_import_sigs {
        let mut imports_sec = Vec::new();
        bytes(&mut imports_sec, b"flisp.platform");
        bytes(&mut imports_sec, b"exchange");
        imports_sec.push(0x00); // func import 0
        uleb(&mut imports_sec, exchange_sig);
        bytes(&mut imports_sec, b"flisp.platform");
        bytes(&mut imports_sec, b"id_hash");
        imports_sec.push(0x00); // func import 1
        uleb(&mut imports_sec, id_hash_sig);
        bytes(&mut imports_sec, b"flisp.platform");
        bytes(&mut imports_sec, b"memory");
        imports_sec.extend([0x02, 0x00, 0x00]); // mem import, limits: min=0
        vector_section(&mut out, 2, 3, &imports_sec);
    }
    vector_section(&mut out, 3, function_count, &signatures);
    super::write_exception_tag(&mut out, exception);
    vector_section(&mut out, 6, global_count, &global_code);
    body.clear();
    bytes(&mut body, b"main");
    index(&mut body, 0, func_base + function_indices[entry]);
    let mut export_count = 1;
    if let Some(worker_export_fn) = linked_worker_entry {
        bytes(&mut body, b"__flisp_worker_entry");
        index(&mut body, 0, worker_export_fn);
        export_count += 1;
    }
    if let Some(cb_export_fn) = linked_eval_host_cb {
        bytes(&mut body, b"__flisp_eval_host_cb");
        index(&mut body, 0, cb_export_fn);
        export_count += 1;
    }
    vector_section(&mut out, 7, export_count, &body);
    if let Some(i) = start {
        body.clear();
        uleb(&mut body, i);
        index(&mut out, 8, body.len());
        out.extend_from_slice(&body);
    }
    write_function_refs(&mut out, &mut body, references);
    data.write_count(&mut out);
    vector_section(&mut out, 10, function_count, &code);
    data.write_section(&mut out);
    if !wasm_debug_entries.is_empty() {
        let count_size = uleb_size(function_count);
        let map_off = |deltas: &[(usize, isize)], orig: u32, body_start: usize| -> usize {
            let o = orig as usize;
            let idx = deltas.partition_point(|&(end, _)| end <= o);
            let adj = if idx == 0 { 0 } else { deltas[idx - 1].1 };
            count_size + body_start + (o as isize + adj).max(0) as usize
        };
        let mut all_rows: Vec<DebugLine<'_>> = Vec::new();
        let mut all_ranges: Vec<Vec<Range<usize>>> = Vec::new();
        let mut meta: Vec<(usize, Range<usize>, Range<usize>)> = Vec::with_capacity(wasm_debug_entries.len());
        for (ei, entry) in wasm_debug_entries.iter().enumerate() {
            let files = &packages[entry.pkg_idx].data.debug.files;
            let r_start = all_rows.len();
            for r in &entry.func.rows {
                let file = files.get(r.file as usize).map(String::as_str).unwrap_or("");
                all_rows.push(DebugLine {
                    offset: map_off(&entry.deltas, r.offset, entry.body_start),
                    file,
                    line: r.line,
                    column: r.column,
                });
            }
            let r_end = all_rows.len();
            let i_start = all_ranges.len();
            for inl in &entry.func.inline {
                let ranges = inl.ranges.iter().map(|&(s, e)| {
                    map_off(&entry.deltas, s, entry.body_start)..map_off(&entry.deltas, e, entry.body_start)
                }).collect();
                all_ranges.push(ranges);
            }
            meta.push((ei, r_start..r_end, i_start..all_ranges.len()));
        }
        let inlines: Vec<Vec<DebugInlineRange<'_>>> = meta.iter().map(|&(ei, _, ref i_range)| {
            let entry = &wasm_debug_entries[ei];
            let files = &packages[entry.pkg_idx].data.debug.files;
            entry.func.inline.iter().enumerate().map(|(i, inl)| DebugInlineRange {
                function: &inl.function,
                call_file: files.get(inl.call_file as usize).map(String::as_str).unwrap_or(""),
                call_line: inl.call_line,
                call_column: inl.call_column,
                parent: inl.parent.map(|p| p as usize),
                ranges: &all_ranges[i_range.start + i],
            }).collect()
        }).collect();
        let param_slices: Vec<Vec<&str>> = meta
            .iter()
            .map(|&(ei, _, _)| wasm_debug_entries[ei].func.params.iter().map(String::as_str).collect())
            .collect();
        fn decode_wasm_var(v: &flisp_ir::PackageDebugVar) -> dwarf::DebugVar<'_> {
            let ty = match v.ty_tag {
                0 => dwarf::DebugType::I64,
                1 => dwarf::DebugType::U64,
                2 => dwarf::DebugType::I32,
                3 => dwarf::DebugType::U32,
                4 => dwarf::DebugType::I16,
                5 => dwarf::DebugType::U16,
                6 => dwarf::DebugType::I8,
                7 => dwarf::DebugType::U8,
                8 => dwarf::DebugType::F64,
                9 => dwarf::DebugType::F32,
                10 => dwarf::DebugType::Bool,
                11 => dwarf::DebugType::Char,
                _ => dwarf::DebugType::Pointer,
            };
            dwarf::DebugVar {
                name: v.name.as_str(),
                ty,
                loc: dwarf::DebugLoc::None,
                live_range: None,
            }
        }
        let typed_param_slices: Vec<Vec<dwarf::DebugVar<'_>>> = meta
            .iter()
            .map(|&(ei, _, _)| wasm_debug_entries[ei].func.typed_params.iter().map(decode_wasm_var).collect())
            .collect();
        let local_slices: Vec<Vec<dwarf::DebugVar<'_>>> = meta
            .iter()
            .map(|&(ei, _, _)| wasm_debug_entries[ei].func.locals.iter().map(decode_wasm_var).collect())
            .collect();
        let sequences: Vec<DebugLineSequence<'_>> = meta.iter().enumerate().map(|(idx, &(ei, ref r_range, _))| {
            let entry = &wasm_debug_entries[ei];
            DebugLineSequence {
                name: &entry.func.name,
                params: &param_slices[idx],
                typed_params: &typed_param_slices[idx],
                locals: &local_slices[idx],
                has_frame_pointer: false,
                cfi: dwarf::DebugCfi::default(),
                start_offset: count_size + entry.body_start,
                end_offset: count_size + entry.body_end,
                rows: &all_rows[r_range.clone()],
                inline: &inlines[idx],
            }
        }).collect();
        if let Some(sections) = dwarf::encode(&sequences, 0, count_size + code.len(), 1, AddressSize::Bits32) {
            for (name, payload) in sections.sections() {
                body.clear();
                bytes(&mut body, name.as_bytes());
                body.extend_from_slice(payload);
                index(&mut out, 0, body.len());
                out.extend_from_slice(&body);
            }
        }
    }
    let image_fingerprint = Fingerprint::hash_bytes(&out);
    Ok(LinkedImage {
        target: TargetTriple::Wasm32, image_fingerprint, bytes: out,
        descriptor_count: 0, stack_map_count: 0, resolved_relocs,
    })
}

#[test]
fn rejects_callable_wrapper_that_forwards_null_to_a_required_parameter() {
    let mut types = TypeTable::default();
    let text = types.intern(Composite::Array(WasmType::Scalar(I8_FIELD)));
    let target = types.intern(Composite::Function { params: vec![WasmType::Ref(text)], result: None });
    let wrapper = types.intern(Composite::Function {
        params: vec![WasmType::Struct, WasmType::NullableRef(text)], result: None,
    });
    let binding = BindingId(1);
    let object = WasmObject {
        fragment: Object {
            types: types.into_graph(),
            functions: vec![
                Function::Imported { signature: target, binding, never: false },
                Function::Wrapper { signature: wrapper, direct: 0, params: 2 },
            ],
            globals: Vec::new(),
        },
        functions: HashMap::new(), globals: HashMap::new(), initializer: None, debug: PackageDebugInfo::default(),
    };
    let payload = object.encode(&HashMap::from([(binding, 0)]), &HashMap::new(), &HashMap::new()).unwrap();
    assert!(matches!(inspect_wasm_object(&payload), Err(err) if err == "invalid Wasm callable wrapper signature"));
}
