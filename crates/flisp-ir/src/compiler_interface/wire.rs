use super::{
    CompilationInterface, ImportEntry, InterfaceBinding, InterfaceProtocolDef,
    InterfaceProtocolImpl, InterfaceProtocolMethodImpl, InterfaceValue,
};
use crate::pkg::{read_count, read_fp, read_str_ref, read_u8, read_u16, read_u32, write_str};
use crate::{FieldDef, FloatWidth, FnArity, HandleKind, IntWidth, ProtocolId, RecordDef, SumDef, Type, TypeDef, TypeDefKind, TypeId, VariantDef};
use flisp_common::{EffectRow, EffectSet, EffectVarId, Fingerprint, SymbolId, SymbolInterner, TargetTriple};
use std::collections::{HashMap, HashSet};

#[path = "type_function_wire.rs"]
mod type_function_wire;

// The checksum covers all preceding bytes, including magic. The nominal
// parameter counts precede the definitions so forward and recursive edges can
// check argument counts without following the edges or revisiting definitions.
const MAGIC: &[u8; 4] = b"FLIF";
const CHECKSUM_LEN: usize = 32;
const MAX_PAYLOAD: usize = 16 * 1024 * 1024;
const MAX_ITEMS: usize = 256 * 1024;
const MAX_DEPTH: usize = 64;

type WireResult<T> = Result<T, String>;

const INT_WIDTHS: &[IntWidth] = {
    use IntWidth::*;
    &[I8, I16, I32, I64, U8, U16, U32, U64, ISize, USize]
};
const FLOAT_WIDTHS: &[FloatWidth] = &[FloatWidth::F32, FloatWidth::F64];
const HANDLES: &[HandleKind] = {
    use HandleKind::*;
    &[File, TcpListener, TcpStream, Process]
};

impl CompilationInterface {
    pub fn encode(&self, syms: &SymbolInterner) -> Result<Vec<u8>, String> {
        let mut out = Encoder {
            bytes: MAGIC.to_vec(), syms, types: &self.types,
            type_function_count: self.type_functions.len(),
            protocol_count: self.protocols.len(),
            protocol_eff_vars: None,
            remaining: MAX_ITEMS,
        };
        out.symbol(self.module)?;
        out.name(self.target.triple_str())?;
        out.flag(self.initialization_required);
        out.flag(self.concurrency_required);
        out.count(self.types.len())?;
        for (index, def) in self.types.iter().enumerate() {
            if def.id.0 as usize != index {
                return Err("interface nominal IDs must be dense and in table order".into());
            }
            out.count(def.type_params.len())?;
        }
        for def in &self.types {
            out.bytes.extend_from_slice(&def.identity.0);
            out.symbol(def.name)?;
            for &param in &def.type_params {
                out.symbol(param)?;
            }
            out.flag(def.derived_eq);
            out.flag(def.is_sendable);
            out.kind(&def.kind, def.type_params.len(), 0)?;
        }
        out.list(&self.type_functions, Encoder::type_function)?;
        out.list(&self.protocols, Encoder::protocol_def)?;
        out.list(&self.protocol_impls, Encoder::protocol_impl)?;
        out.list(&self.exports, |out, (name, binding)| {
            out.symbol(*name)?;
            out.binding(binding)
        })?;
        validate_declarations(&self.types, &self.protocols, &self.protocol_impls, &self.exports)?;
        if out.bytes.len() > MAX_PAYLOAD {
            return Err(".fli payload exceeds size limit".into());
        }
        let checksum = Fingerprint::hash_bytes(&out.bytes);
        out.bytes.extend_from_slice(&checksum.0);
        Ok(out.bytes)
    }

    pub fn decode(bytes: &[u8], syms: &mut SymbolInterner) -> Result<Self, String> {
        if !bytes.starts_with(MAGIC) {
            return Err("invalid .fli magic header".into());
        }
        let payload_len = bytes.len().checked_sub(CHECKSUM_LEN)
            .filter(|&len| len >= MAGIC.len())
            .ok_or("truncated .fli envelope")?;
        if payload_len > MAX_PAYLOAD {
            return Err(".fli payload exceeds size limit".into());
        }
        let (data, checksum) = bytes.split_at(payload_len);
        if Fingerprint::hash_bytes(data).0 != checksum {
            return Err(".fli checksum mismatch".into());
        }
        let mut input = Decoder {
            data, cursor: MAGIC.len(), syms, param_counts: Vec::new(),
            type_function_count: 0, protocol_count: 0, allow_protocol_eff_vars: false,
            remaining: MAX_ITEMS,
        };
        let module = input.symbol()?;
        let triple = input.name()?;
        let target = TargetTriple::parse(triple).filter(|t| t.triple_str() == triple)
            .ok_or_else(|| format!("invalid .fli target triple `{triple}`"))?;
        let initialization_required = input.flag()?;
        let concurrency_required = input.flag()?;
        let count = input.count(43)?; // parameter count, fingerprint, name, two flags, kind
        input.param_counts = input.collect(count, |input| input.count(4))?;
        let mut types = Vec::with_capacity(count);
        for index in 0..count {
            let id = TypeId(index as u32);
            let identity = read_fp(input.data, &mut input.cursor)?;
            let name = input.symbol()?;
            let params = input.param_counts[index];
            let type_params = input.collect(params, Decoder::symbol)?;
            let derived_eq = input.flag()?;
            let is_sendable = input.flag()?;
            let kind = input.kind(params, 0)?;
            types.push(TypeDef { id, identity, abi_identity: identity, name, type_params, kind, derived_eq, is_sendable });
        }
        // The table length is known before decoding any body, so forward and
        // recursive references need only an index check, not graph expansion.
        let count = input.count(9)?; // name, parameter count, body tag
        input.type_function_count = count;
        let type_functions = input.collect(count, Decoder::type_function)?;
        let proto_count = input.count(40)?;
        input.protocol_count = proto_count;
        let protocols = input.collect(proto_count, Decoder::protocol_def)?;
        let protocol_impls = input.list(9, Decoder::protocol_impl)?;
        let exports = input.list(5, |input| Ok((input.symbol()?, input.binding()?)))?;
        if input.cursor != data.len() {
            return Err("trailing bytes in .fli payload".into());
        }
        validate_declarations(&types, &protocols, &protocol_impls, &exports)?;
        Ok(Self { module, target, initialization_required, concurrency_required, types, type_functions, protocols, protocol_impls, exports })
    }
}

struct Encoder<'a> {
    bytes: Vec<u8>,
    syms: &'a SymbolInterner,
    types: &'a [TypeDef],
    type_function_count: usize,
    protocol_count: usize,
    protocol_eff_vars: Option<HashMap<EffectVarId, u32>>,
    remaining: usize,
}

impl Encoder<'_> {
    fn tag(&mut self, tag: u8) { self.bytes.push(tag); }
    fn flag(&mut self, flag: bool) { self.tag(u8::from(flag)); }
    fn word(&mut self, word: u32) { self.bytes.extend_from_slice(&word.to_le_bytes()); }

    fn index(&mut self, index: usize) -> WireResult<()> {
        self.word(u32::try_from(index).map_err(|_| "interface index is too large")?);
        Ok(())
    }

    fn count(&mut self, count: usize) -> WireResult<()> {
        spend(&mut self.remaining, count)?;
        self.word(count as u32);
        Ok(())
    }

    fn list<T>(&mut self, values: &[T], mut write: impl FnMut(&mut Self, &T) -> WireResult<()>) -> WireResult<()> {
        self.count(values.len())?;
        for value in values {
            write(self, value)?;
        }
        Ok(())
    }

    fn name(&mut self, name: &str) -> WireResult<()> {
        if name.len() > MAX_PAYLOAD.saturating_sub(self.bytes.len() + 4) {
            return Err(".fli payload exceeds size limit".into());
        }
        write_str(&mut self.bytes, name);
        Ok(())
    }

    fn symbol(&mut self, symbol: SymbolId) -> WireResult<()> {
        if symbol.0 as usize >= self.syms.len() {
            return Err("invalid symbol in interface declaration".into());
        }
        self.name(self.syms.resolve(symbol))
    }

    fn effects(&mut self, effects: EffectSet) -> WireResult<()> {
        self.bytes.extend_from_slice(&checked_effects(effects)?.bits().to_le_bytes());
        Ok(())
    }

    fn discriminant<T: PartialEq>(&mut self, allowed: &[T], value: &T) -> WireResult<()> {
        let tag = allowed.iter().position(|x| x == value).ok_or("unsupported .fli discriminant")?;
        self.tag(tag as u8);
        Ok(())
    }

    fn arity(&mut self, params: usize, arity: &FnArity) -> WireResult<()> {
        check_arity(params, arity)?;
        self.index(arity.optional)?;
        self.list(&arity.keys, |out, key| out.symbol(*key))
    }

    fn ty(&mut self, ty: &Type, generics: usize, depth: usize) -> WireResult<()> {
        check_depth(depth)?;
        spend(&mut self.remaining, 1)?;
        let nested = |out: &mut Self, t: &Type| out.ty(t, generics, depth + 1);
        use Type::*;
        let (tag, inner) = match ty {
            Unit => (0, None), Bool => (1, None), Never => (2, None), Char => (3, None),
            Int(width) => {
                self.tag(4);
                return self.discriminant(INT_WIDTHS, width);
            }
            Float(width) => {
                self.tag(5);
                return self.discriminant(FLOAT_WIDTHS, width);
            }
            BigInt => (6, None), String => (7, None), Symbol => (8, None), Datum => (9, None),
            Syntax => (10, None), Any => (11, None), Environment => (12, None), Operative => (13, None),
            Cell(t) => (14, Some(t)), Buffer(t) => (15, Some(t)),
            Array { elem, len } => {
                self.tag(16);
                self.bytes.extend_from_slice(&len.to_le_bytes());
                return nested(self, elem);
            }
            Slice(t) => (17, Some(t)), ReadSlice(t) => (18, Some(t)), FrozenBuffer(t) => (19, Some(t)),
            ScratchSlice { .. } => return Err("scratch slice cannot cross a compilation interface".into()),
            Continuation(t) => (21, Some(t)), Channel(t) => (22, Some(t)), Task(t) => (23, Some(t)),
            TaskScope => (24, None),
            Handle(kind) => {
                self.tag(25);
                return self.discriminant(HANDLES, kind);
            }
            Fn { params, arity, rest, ret, effects } => {
                if !effects.vars.is_empty() && self.protocol_eff_vars.is_none() {
                    return Err("unresolved effect variable in interface type".into());
                }
                self.tag(26);
                self.list(params, nested)?;
                self.arity(params.len(), arity)?;
                self.flag(rest.is_some());
                if let Some(rest) = rest {
                    nested(self, rest)?;
                }
                nested(self, ret)?;
                let mut canonical_vars = Vec::with_capacity(effects.vars.len());
                if let Some(map) = self.protocol_eff_vars.as_mut() {
                    let mut unseen = Vec::new();
                    for &v in &effects.vars {
                        if let Some(&id) = map.get(&v) {
                            canonical_vars.push(id);
                        } else {
                            unseen.push(v);
                        }
                    }
                    for v in unseen {
                        let next = map.len() as u32;
                        canonical_vars.push(*map.entry(v).or_insert(next));
                    }
                    canonical_vars.sort_unstable();
                    canonical_vars.dedup();
                }
                self.effects(effects.concrete)?;
                return self.list(&canonical_vars, |out, &v| {
                    out.word(v);
                    Ok(())
                });
            }
            Named { def, args } => {
                let nominal = self.types.get(def.0 as usize).ok_or("invalid interface nominal ID")?;
                check_nominal_arity(nominal.type_params.len(), args.len())?;
                self.tag(27);
                self.word(def.0);
                return self.list(args, nested);
            }
            Var(_) => return Err("unresolved inference variable in interface type".into()),
            GenericParam(index) => {
                check_generic(*index, generics)?;
                self.tag(29);
                self.word(*index);
                return Ok(());
            }
        };
        self.tag(tag);
        if let Some(inner) = inner {
            nested(self, inner)?;
        }
        Ok(())
    }

    fn kind(&mut self, kind: &TypeDefKind, generics: usize, depth: usize) -> WireResult<()> {
        check_depth(depth)?;
        match kind {
            TypeDefKind::Record(record) => {
                self.tag(0);
                self.list(&record.fields, |out, field| {
                    out.symbol(field.name)?;
                    out.flag(field.mutable);
                    out.ty(&field.ty, generics, depth + 1)
                })
            }
            TypeDefKind::Sum(sum) => {
                self.tag(1);
                self.list(&sum.variants, |out, variant| {
                    out.symbol(variant.name)?;
                    out.word(variant.tag);
                    out.list(&variant.fields, |out, ty| out.ty(ty, generics, depth + 1))
                })?;
                check_variants(sum)
            }
            TypeDefKind::Opaque { underlying } => {
                self.tag(2);
                self.flag(underlying.is_some());
                if let Some(kind) = underlying {
                    self.kind(kind, generics, depth + 1)?;
                }
                Ok(())
            }
        }
    }

    fn value_sig(&mut self, signature: &InterfaceValue) -> WireResult<()> {
        self.ty(&signature.ty, 0, 0)?;
        self.effects(signature.effects)?;
        self.flag(signature.isolate_safe);
        self.flag(signature.entry.is_some());
        if let Some(entry) = &signature.entry {
            self.list(&entry.params, |out, ty| out.ty(ty, 0, 0))?;
            self.ty(&entry.ret, 0, 0)?;
            self.effects(entry.effects)?;
            validate_entry(&signature.ty, entry)?;
        }
        Ok(())
    }

    fn protocol_def(&mut self, proto: &InterfaceProtocolDef) -> WireResult<()> {
        self.bytes.extend_from_slice(&proto.identity.0);
        self.symbol(proto.name)?;
        self.symbol(proto.type_param)?;
        self.list(&proto.methods, |out, (name, ty)| {
            out.symbol(*name)?;
            out.protocol_eff_vars = Some(HashMap::new());
            let res = out.ty(ty, 1, 0);
            out.protocol_eff_vars = None;
            res
        })
    }

    fn protocol_impl(&mut self, imp: &InterfaceProtocolImpl) -> WireResult<()> {
        if imp.proto_id.0 as usize >= self.protocol_count {
            return Err("invalid interface protocol ID".into());
        }
        self.word(imp.proto_id.0);
        self.ty(&imp.target_type, 0, 0)?;
        self.list(&imp.methods, |out, m| {
            out.symbol(m.method_name)?;
            out.symbol(m.owner)?;
            out.symbol(m.symbol)?;
            out.protocol_eff_vars = Some(HashMap::new());
            let res = out.value_sig(&m.signature);
            out.protocol_eff_vars = None;
            res
        })
    }

    fn binding(&mut self, binding: &InterfaceBinding) -> WireResult<()> {
        match binding {
            InterfaceBinding::Value { owner, symbol, signature } => {
                self.tag(0);
                self.symbol(*owner)?;
                self.symbol(*symbol)?;
                self.protocol_eff_vars = Some(HashMap::new());
                let res = self.value_sig(signature);
                self.protocol_eff_vars = None;
                res?;
            }
            InterfaceBinding::Type(id) => { self.tag(1); self.word(id.0); }
            InterfaceBinding::RecordCtor(id) => { self.tag(2); self.word(id.0); }
            InterfaceBinding::FieldGet(id, field) => { self.tag(3); self.word(id.0); self.index(*field)?; }
            InterfaceBinding::FieldSet(id, field) => { self.tag(4); self.word(id.0); self.index(*field)?; }
            InterfaceBinding::VariantCtor { type_id, tag, arity } => {
                self.tag(5);
                self.word(type_id.0);
                self.word(*tag);
                self.index(*arity)?;
            }
            InterfaceBinding::TypeFunction(index) => {
                check_type_function_id(*index, self.type_function_count)?;
                self.tag(6);
                self.index(*index)?;
            }
            InterfaceBinding::Protocol(id) => {
                if id.0 as usize >= self.protocol_count {
                    return Err("invalid interface protocol ID".into());
                }
                self.tag(7);
                self.word(id.0);
            }
            InterfaceBinding::ProtocolMethod { proto_id, method_idx } => {
                if proto_id.0 as usize >= self.protocol_count {
                    return Err("invalid interface protocol ID".into());
                }
                self.tag(8);
                self.word(proto_id.0);
                self.index(*method_idx)?;
            }
        }
        Ok(())
    }
}

struct Decoder<'a, 's> {
    data: &'a [u8],
    cursor: usize,
    syms: &'s mut SymbolInterner,
    param_counts: Vec<usize>,
    type_function_count: usize,
    protocol_count: usize,
    allow_protocol_eff_vars: bool,
    remaining: usize,
}

impl<'a> Decoder<'a, '_> {
    fn tag(&mut self) -> WireResult<u8> { read_u8(self.data, &mut self.cursor) }
    fn word(&mut self) -> WireResult<u32> { read_u32(self.data, &mut self.cursor) }
    fn index(&mut self) -> WireResult<usize> { Ok(self.word()? as usize) }
    fn name(&mut self) -> WireResult<&'a str> { read_str_ref(self.data, &mut self.cursor) }

    fn flag(&mut self) -> WireResult<bool> {
        match self.tag()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("invalid .fli boolean flag".into()),
        }
    }

    fn count(&mut self, min_size: usize) -> WireResult<usize> {
        let count = read_count(self.data, &mut self.cursor, min_size)?;
        spend(&mut self.remaining, count)?;
        Ok(count)
    }

    fn collect<T>(&mut self, count: usize, mut read: impl FnMut(&mut Self) -> WireResult<T>) -> WireResult<Vec<T>> {
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            values.push(read(self)?);
        }
        Ok(values)
    }

    fn list<T>(&mut self, min_size: usize, read: impl FnMut(&mut Self) -> WireResult<T>) -> WireResult<Vec<T>> {
        let count = self.count(min_size)?;
        self.collect(count, read)
    }

    fn symbol(&mut self) -> WireResult<SymbolId> {
        let name = self.name()?;
        Ok(self.syms.intern(name))
    }

    fn effects(&mut self) -> WireResult<EffectSet> {
        checked_effects(EffectSet(read_u16(self.data, &mut self.cursor)?))
    }

    fn discriminant<T: Copy>(&mut self, allowed: &[T]) -> WireResult<T> {
        let tag = self.tag()?;
        allowed.get(tag as usize).copied().ok_or_else(|| format!("invalid .fli type discriminant {tag}"))
    }

    fn arity(&mut self, params: usize) -> WireResult<FnArity> {
        let optional = self.index()?;
        let keys = self.list(4, Self::symbol)?;
        let arity = FnArity { optional, keys, nullable_payloads: Vec::new() };
        check_arity(params, &arity)?;
        Ok(arity)
    }

    fn ty(&mut self, generics: usize, depth: usize) -> WireResult<Type> {
        check_depth(depth)?;
        spend(&mut self.remaining, 1)?;
        let nested = |input: &mut Self| input.ty(generics, depth + 1);
        let boxed = |input: &mut Self| nested(input).map(Box::new);
        use Type::*;
        Ok(match self.tag()? {
            0 => Unit, 1 => Bool, 2 => Never, 3 => Char,
            4 => Int(self.discriminant(INT_WIDTHS)?), 5 => Float(self.discriminant(FLOAT_WIDTHS)?),
            6 => BigInt, 7 => String, 8 => Symbol, 9 => Datum,
            10 => Syntax, 11 => Any, 12 => Environment, 13 => Operative,
            14 => Cell(boxed(self)?), 15 => Buffer(boxed(self)?),
            16 => {
                let (len, _) = self.data[self.cursor..].split_first_chunk::<8>().ok_or("truncated .fli array length")?;
                self.cursor += 8;
                let len = u64::from_le_bytes(*len);
                let elem = boxed(self)?;
                let stride = u64::from(crate::native_element_stride(&elem));
                if len > crate::type_resolution::MAX_ARRAY_PAYLOAD_BYTES / stride {
                    return Err(".fli array length exceeds the native object size limit".into());
                }
                Array { len, elem }
            }
            17 => Slice(boxed(self)?), 18 => ReadSlice(boxed(self)?), 19 => FrozenBuffer(boxed(self)?),
            21 => Continuation(boxed(self)?), 22 => Channel(boxed(self)?), 23 => Task(boxed(self)?),
            24 => TaskScope, 25 => Handle(self.discriminant(HANDLES)?),
            26 => {
                let params = self.list(1, nested)?;
                let arity = self.arity(params.len())?;
                let rest = if self.flag()? { Some(boxed(self)?) } else { None };
                let ret = boxed(self)?;
                let concrete = self.effects()?;
                let var_ids = self.list(4, |input| input.word())?;
                if !var_ids.is_empty() && !self.allow_protocol_eff_vars {
                    return Err("unresolved effect variable in .fli type".into());
                }
                if var_ids.iter().any(|&v| (v & (1u32 << 31)) != 0) {
                    return Err("invalid effect variable ID in .fli type".into());
                }
                let mut vars: Vec<EffectVarId> = var_ids.into_iter().map(EffectVarId).collect();
                vars.sort_unstable();
                vars.dedup();
                let effects = EffectRow { concrete, vars };
                Fn { params, arity, rest, ret, effects }
            }
            27 => {
                let def = TypeId(self.word()?);
                let expected = *self.param_counts.get(def.0 as usize).ok_or("invalid interface nominal ID")?;
                let count = self.count(1)?;
                check_nominal_arity(expected, count)?;
                Named { def, args: self.collect(count, nested)? }
            }
            29 => {
                let index = self.word()?;
                check_generic(index, generics)?;
                GenericParam(index)
            }
            tag => return Err(format!("invalid .fli type tag {tag}")),
        })
    }

    fn kind(&mut self, generics: usize, depth: usize) -> WireResult<TypeDefKind> {
        check_depth(depth)?;
        Ok(match self.tag()? {
            0 => TypeDefKind::Record(RecordDef { fields: self.list(6, |input| {
                let name = input.symbol()?;
                let mutable = input.flag()?;
                let ty = input.ty(generics, depth + 1)?;
                Ok(FieldDef { name, mutable, ty })
            })? }),
            1 => {
                let variants = self.list(12, |input| Ok(VariantDef {
                    name: input.symbol()?,
                    tag: input.word()?,
                    fields: input.list(1, |input| input.ty(generics, depth + 1))?,
                }))?;
                let sum = SumDef { variants };
                check_variants(&sum)?;
                TypeDefKind::Sum(sum)
            }
            2 => TypeDefKind::Opaque {
                underlying: if self.flag()? { Some(Box::new(self.kind(generics, depth + 1)?)) } else { None },
            },
            tag => return Err(format!("invalid .fli nominal kind {tag}")),
        })
    }

    fn type_id(&mut self) -> WireResult<TypeId> {
        let id = self.word()?;
        if id as usize >= self.param_counts.len() {
            return Err("invalid interface nominal ID".into());
        }
        Ok(TypeId(id))
    }

    fn value_sig(&mut self) -> WireResult<InterfaceValue> {
        let ty = self.ty(0, 0)?;
        let effects = self.effects()?;
        let isolate_safe = self.flag()?;
        let entry = if self.flag()? {
            let entry = ImportEntry {
                params: self.list(1, |input| input.ty(0, 0))?,
                ret: self.ty(0, 0)?,
                effects: self.effects()?,
            };
            validate_entry(&ty, &entry)?;
            Some(entry)
        } else {
            None
        };
        Ok(InterfaceValue { ty, effects, entry, isolate_safe })
    }

    fn protocol_id(&mut self) -> WireResult<ProtocolId> {
        let id = self.word()?;
        if id as usize >= self.protocol_count {
            return Err("invalid interface protocol ID".into());
        }
        Ok(ProtocolId(id))
    }

    fn protocol_def(&mut self) -> WireResult<InterfaceProtocolDef> {
        let identity = read_fp(self.data, &mut self.cursor)?;
        let name = self.symbol()?;
        let type_param = self.symbol()?;
        let methods = self.list(5, |input| {
            let mname = input.symbol()?;
            input.allow_protocol_eff_vars = true;
            let ty = input.ty(1, 0);
            input.allow_protocol_eff_vars = false;
            Ok((mname, ty?))
        })?;
        Ok(InterfaceProtocolDef { identity, name, type_param, methods })
    }

    fn protocol_impl(&mut self) -> WireResult<InterfaceProtocolImpl> {
        let proto_id = self.protocol_id()?;
        let target_type = self.ty(0, 0)?;
        let methods = self.list(15, |input| {
            let method_name = input.symbol()?;
            let owner = input.symbol()?;
            let symbol = input.symbol()?;
            input.allow_protocol_eff_vars = true;
            let signature = input.value_sig();
            input.allow_protocol_eff_vars = false;
            Ok(InterfaceProtocolMethodImpl { method_name, owner, symbol, signature: signature? })
        })?;
        Ok(InterfaceProtocolImpl { proto_id, target_type, methods })
    }

    fn binding(&mut self) -> WireResult<InterfaceBinding> {
        Ok(match self.tag()? {
            0 => {
                let owner = self.symbol()?;
                let symbol = self.symbol()?;
                self.allow_protocol_eff_vars = true;
                let signature = self.value_sig();
                self.allow_protocol_eff_vars = false;
                InterfaceBinding::Value { owner, symbol, signature: signature? }
            }
            1 => InterfaceBinding::Type(self.type_id()?),
            2 => InterfaceBinding::RecordCtor(self.type_id()?),
            3 => InterfaceBinding::FieldGet(self.type_id()?, self.index()?),
            4 => InterfaceBinding::FieldSet(self.type_id()?, self.index()?),
            5 => InterfaceBinding::VariantCtor { type_id: self.type_id()?, tag: self.word()?, arity: self.index()? },
            6 => {
                let index = self.index()?;
                check_type_function_id(index, self.type_function_count)?;
                InterfaceBinding::TypeFunction(index)
            }
            7 => InterfaceBinding::Protocol(self.protocol_id()?),
            8 => InterfaceBinding::ProtocolMethod { proto_id: self.protocol_id()?, method_idx: self.index()? },
            tag => return Err(format!("invalid .fli export tag {tag}")),
        })
    }
}

fn check_type_function_id(index: usize, count: usize) -> WireResult<()> {
    if index >= count {
        return Err("invalid interface type function ID".into());
    }
    Ok(())
}

fn spend(remaining: &mut usize, items: usize) -> WireResult<()> {
    *remaining = remaining.checked_sub(items).ok_or(".fli declaration item limit exceeded")?;
    Ok(())
}

fn check_depth(depth: usize) -> WireResult<()> {
    if depth >= MAX_DEPTH {
        return Err(".fli type nesting limit exceeded".into());
    }
    Ok(())
}

fn checked_effects(effects: EffectSet) -> WireResult<EffectSet> {
    if !effects.is_subeffect_of(EffectSet::TOP) {
        return Err("invalid .fli effect bits".into());
    }
    Ok(effects)
}

fn check_generic(index: u32, generics: usize) -> WireResult<()> {
    if index as usize >= generics {
        return Err("unbound generic parameter in interface type".into());
    }
    Ok(())
}

fn check_nominal_arity(expected: usize, actual: usize) -> WireResult<()> {
    if actual != expected {
        return Err(format!("invalid interface nominal argument count: expected {expected}, found {actual}"));
    }
    Ok(())
}

fn check_arity(params: usize, arity: &FnArity) -> WireResult<()> {
    if params.checked_sub(arity.keys.len()).is_none_or(|positional| arity.optional > positional) {
        return Err("invalid .fli callable arity".into());
    }
    if arity.keys.len() > 1 {
        let mut seen = HashSet::new();
        if !arity.keys.iter().all(|key| seen.insert(*key)) {
            return Err("duplicate .fli callable keyword".into());
        }
    }
    Ok(())
}

fn validate_entry(ty: &Type, entry: &ImportEntry) -> WireResult<()> {
    let Type::Fn { params, arity, rest, ret, effects } = ty else {
        return Err("non-callable interface value has a direct entry".into());
    };
    // The source shape has already passed check_arity. Raw slots are required
    // parameters, optional flag/value pairs, the rest buffer, then key pairs.
    let key_start = params.len() - arity.keys.len();
    let required = key_start - arity.optional;
    let raw_len = params.len() + arity.optional + arity.keys.len() + usize::from(rest.is_some());
    if entry.params.len() != raw_len {
        return Err("invalid .fli direct entry arity".into());
    }
    let mut raw = entry.params.iter();
    let default_pair = |raw: &mut std::slice::Iter<'_, Type>, ty: &Type| {
        raw.next() == Some(&Type::Bool) && raw.next() == Some(ty)
    };
    if !params[..required].iter().all(|ty| raw.next() == Some(ty))
        || !params[required..key_start].iter().all(|ty| default_pair(&mut raw, ty))
        || !rest.as_ref().is_none_or(|elem| matches!(raw.next(), Some(Type::Buffer(actual)) if actual == elem))
        || !params[key_start..].iter().all(|ty| default_pair(&mut raw, ty))
        || entry.ret != **ret
        || !entry.effects.is_subeffect_of(effects.upper_bound())
    {
        return Err(".fli direct entry does not match callable type".into());
    }
    Ok(())
}

fn check_variants(sum: &SumDef) -> WireResult<()> {
    if sum.variants.windows(2).any(|pair| pair[0].tag >= pair[1].tag) {
        let mut seen = HashSet::new();
        if !sum.variants.iter().all(|v| seen.insert(v.tag)) {
            return Err("duplicate .fli variant tag".into());
        }
    }
    Ok(())
}

fn validate_declarations(
    types: &[TypeDef],
    protocols: &[InterfaceProtocolDef],
    protocol_impls: &[InterfaceProtocolImpl],
    exports: &[(SymbolId, InterfaceBinding)],
) -> WireResult<()> {
    use InterfaceBinding::*;
    let mut identities = HashSet::new();
    if types.len() > 1 && !types.iter().all(|def| identities.insert(def.identity)) {
        return Err("duplicate .fli nominal identity".into());
    }
    if protocols.len() > 1 {
        let mut proto_ids = HashSet::new();
        if !protocols.iter().all(|def| proto_ids.insert(def.identity)) {
            return Err("duplicate .fli protocol identity".into());
        }
    }
    for proto in protocols {
        if proto.methods.is_empty() {
            return Err("empty protocol in .fli".into());
        }
        let mut method_names = HashSet::new();
        for (mname, mty) in &proto.methods {
            if !method_names.insert(*mname) {
                return Err("duplicate .fli protocol method name".into());
            }
            if !matches!(mty, crate::Type::Fn { .. }) {
                return Err("non-function method signature in .fli protocol".into());
            }
        }
    }
    for imp in protocol_impls {
        let proto = protocols
            .get(imp.proto_id.0 as usize)
            .ok_or("invalid interface protocol ID in protocol impl")?;
        if imp.methods.len() != proto.methods.len() {
            return Err("protocol impl method count mismatch in .fli".into());
        }
        let mut seen_methods = HashSet::new();
        for m in &imp.methods {
            if !seen_methods.insert(m.method_name) {
                return Err("duplicate method in .fli protocol impl".into());
            }
            if !proto.methods.iter().any(|(pname, _)| *pname == m.method_name) {
                return Err("unknown method in .fli protocol impl".into());
            }
            if !matches!(m.signature.ty, crate::Type::Fn { .. }) {
                return Err("non-function method binding in .fli protocol impl".into());
            }
        }
    }

    let mut names = HashSet::new();
    let mut sparse_variants = HashMap::<TypeId, HashMap<u32, usize>>::new();
    for (name, export) in exports {
        if exports.len() > 1 && !names.insert(*name) {
            return Err("duplicate .fli export name".into());
        }
        let id = match *export {
            Value { .. } | TypeFunction(_) => continue,
            Protocol(pid) => {
                if pid.0 as usize >= protocols.len() {
                    return Err("invalid interface protocol ID".into());
                }
                continue;
            }
            ProtocolMethod { proto_id, method_idx } => {
                let proto = protocols.get(proto_id.0 as usize).ok_or("invalid interface protocol ID")?;
                if method_idx >= proto.methods.len() {
                    return Err("invalid interface protocol method index".into());
                }
                continue;
            }
            Type(id) | RecordCtor(id) | FieldGet(id, _) | FieldSet(id, _) => id,
            VariantCtor { type_id, .. } => type_id,
        };
        let def = types.get(id.0 as usize).ok_or("invalid interface nominal ID")?;
        let effective_kind = match &def.kind {
            TypeDefKind::Opaque { underlying: Some(inner) } => inner.as_ref(),
            other => other,
        };
        let valid = match (export, effective_kind) {
            (Type(_), _) | (RecordCtor(_), TypeDefKind::Record(_)) => true,
            (FieldGet(_, index), TypeDefKind::Record(record)) => *index < record.fields.len(),
            (FieldSet(_, index), TypeDefKind::Record(record)) => record.fields.get(*index).is_some_and(|f| f.mutable),
            (VariantCtor { tag, arity, .. }, TypeDefKind::Sum(sum)) => {
                let count = if let Some(variant) = sum.variants.get(*tag as usize).filter(|v| v.tag == *tag) {
                    Some(variant.fields.len())
                } else {
                    sparse_variants.entry(id).or_insert_with(|| {
                        sum.variants.iter().map(|v| (v.tag, v.fields.len())).collect()
                    }).get(tag).copied()
                };
                count == Some(*arity)
            }
            _ => false,
        };
        if !valid {
            return Err("invalid record or variant export in .fli".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TypeConstExpr, TypeConstExprKind as Const, TypeConstOp, TypeExpr, TypeFunctionDef, TypeFunctionParam, TypeParamKind, TypeResolutionCache};
    use flisp_common::{DiagnosticBag, FileId, Span};

    fn interface(syms: &mut SymbolInterner) -> CompilationInterface {
        let module = syms.intern("example");
        let owner = syms.intern("upstream");
        let original = syms.intern("build");
        let alias = syms.intern("make");
        let record = syms.intern("Record");
        let list = syms.intern("List");
        let opaque = syms.intern("Opaque");
        let item = syms.intern("item");
        let t = syms.intern("T");
        let nil = syms.intern("Nil");
        let cons = syms.intern("Cons");
        let setter = syms.intern("set-Record-item!");
        let getter = syms.intern("Record-item");
        let keyword = syms.intern("port");
        let saved = syms.intern("saved");

        let named = |id, arg| Type::Named { def: TypeId(id), args: vec![arg] };
        let array = Type::Array { elem: Box::new(Type::Int(IntWidth::U64)), len: 1 << 33 };
        let argument = named(0, Type::String);
        let result = Type::Named { def: TypeId(2), args: vec![] };
        let port = Type::Handle(HandleKind::TcpListener);
        let fn_ty = Type::Fn {
            params: vec![argument.clone(), Type::Int(IntWidth::I32), port.clone()],
            arity: FnArity { optional: 1, keys: vec![keyword], nullable_payloads: Vec::new() },
            rest: Some(Box::new(array.clone())),
            ret: Box::new(result.clone()),
            effects: EffectRow::concrete(EffectSet::READ),
        };
        let direct = InterfaceValue {
            ty: fn_ty.clone(),
            effects: EffectSet::ALLOC,
            entry: Some(ImportEntry {
                params: vec![argument, Type::Bool, Type::Int(IntWidth::I32), Type::Buffer(Box::new(array)), Type::Bool, port],
                ret: result,
                effects: EffectSet::READ,
            }),
            isolate_safe: true,
        };
        let field = FieldDef { name: item, ty: named(1, Type::GenericParam(0)), mutable: true };
        CompilationInterface {
            module,
            target: TargetTriple::LinuxAarch64,
            initialization_required: true,
            concurrency_required: false,
            types: vec![
                TypeDef {
                    id: TypeId(0),
                    identity: TypeDef::declaration_identity("example", "Record", 0),
                    abi_identity: TypeDef::declaration_identity("example", "Record", 0),
                    name: record,
                    type_params: vec![t],
                    kind: TypeDefKind::Record(RecordDef { fields: vec![field] }),
                    derived_eq: true,
                    is_sendable: false,
                },
                TypeDef {
                    id: TypeId(1),
                    identity: TypeDef::declaration_identity("example", "List", 0),
                    abi_identity: TypeDef::declaration_identity("example", "List", 0),
                    name: list,
                    type_params: vec![t],
                    kind: TypeDefKind::Sum(SumDef { variants: vec![
                        VariantDef { name: cons, tag: 9, fields: vec![named(0, Type::GenericParam(0))] },
                        VariantDef { name: nil, tag: 3, fields: vec![] },
                    ] }),
                    derived_eq: true,
                    is_sendable: true,
                },
                TypeDef {
                    id: TypeId(2),
                    identity: TypeDef::declaration_identity("upstream", "Opaque", 0),
                    abi_identity: TypeDef::declaration_identity("upstream", "Opaque", 0),
                    name: opaque,
                    type_params: Vec::new(),
                    kind: TypeDefKind::Opaque { underlying: Some(Box::new(TypeDefKind::Record(
                        RecordDef { fields: vec![FieldDef { name: item, ty: Type::Float(FloatWidth::F32), mutable: false }] },
                    ))) },
                    derived_eq: false,
                    is_sendable: true,
                },
            ],
            type_functions: Vec::new(),
            protocols: Vec::new(),
            protocol_impls: Vec::new(),
            exports: vec![
                (alias, InterfaceBinding::Value { owner, symbol: original, signature: direct }),
                (saved, InterfaceBinding::Value {
                    owner: module, symbol: saved,
                    signature: InterfaceValue { ty: fn_ty, effects: EffectSet::READ, entry: None, isolate_safe: false },
                }),
                (record, InterfaceBinding::Type(TypeId(0))),
                (syms.intern("make-Record"), InterfaceBinding::RecordCtor(TypeId(0))),
                (getter, InterfaceBinding::FieldGet(TypeId(0), 0)),
                (setter, InterfaceBinding::FieldSet(TypeId(0), 0)),
                (cons, InterfaceBinding::VariantCtor { type_id: TypeId(1), tag: 9, arity: 1 }),
            ],
        }
    }

    #[test]
    fn checked_interface_preserves_recursive_layout_and_raw_entry_across_interners() {
        let mut producer = SymbolInterner::new();
        let original = interface(&mut producer);
        let bytes = original.encode(&producer).unwrap();

        let mut consumer = SymbolInterner::new();
        consumer.intern("saved");
        consumer.intern("item");
        let decoded = CompilationInterface::decode(&bytes, &mut consumer).unwrap();
        assert_eq!(decoded, interface(&mut consumer));
        assert_eq!(bytes, decoded.encode(&consumer).unwrap());

        let contract = |interface: &CompilationInterface, syms| {
            let InterfaceBinding::Value { signature, .. } = &interface.exports[0].1 else {
                panic!("expected a reexported direct entry");
            };
            signature.entry.as_ref().unwrap().params[0].linkage_contract(&interface.types, syms)
        };
        assert_eq!(contract(&original, &producer), contract(&decoded, &consumer));
    }

    fn alias_interface(syms: &mut SymbolInterner, scope: u32) -> CompilationInterface {
        let mut interface = interface(syms);
        let span = Span::new(FileId(scope), scope, scope + 1);
        let app = |head, args| TypeExpr::App(Box::new(head), args, span);
        let constant = |kind| TypeConstExpr { kind, span };
        let value = |kind| TypeExpr::Value(constant(kind));
        let var = |name| constant(Const::Var(name));
        let named = |name| TypeExpr::Named(name, span);
        let mut local = |name| syms.intern(&format!("{name} (type scope {scope})"));
        let (t, n, flag, x, y, temp, helper_t, helper_n) = (
            local("T"), local("n"), local("flag"), local("x"), local("y"),
            local("temp"), local("helper-T"), local("helper-n"),
        );
        let array = syms.intern("Array");
        let key = syms.intern("extra");
        let public = syms.intern("Public");
        let param = |name, kind| TypeFunctionParam { name, kind };
        let op = |op, left, right| Const::Op(op, vec![left, right]);
        use TypeParamKind::{Bool, I64, Type};
        interface.type_functions = vec![
            TypeFunctionDef {
                name: public,
                span,
                params: vec![param(t, Type), param(n, I64), param(flag, Bool)],
                body: TypeExpr::Let {
                    bindings: vec![
                        (x, constant(Const::Let(
                            vec![(temp, var(n))],
                            Box::new(constant(op(TypeConstOp::Add, var(temp), constant(Const::Int(2))))),
                        ))),
                        (y, var(n)),
                    ],
                    body: Box::new(TypeExpr::If {
                        condition: var(flag),
                        then_ty: Box::new(TypeExpr::Fn {
                            params: vec![
                                named(t),
                                app(named(array), vec![named(t), value(Const::Var(x))]),
                                TypeExpr::Nominal(TypeId(2), span),
                            ],
                            arity: FnArity { optional: 1, keys: vec![key], nullable_payloads: Vec::new() },
                            rest: Some(Box::new(named(t))),
                            ret: Box::new(app(TypeExpr::TypeFn(1, span), vec![
                                named(t), value(op(TypeConstOp::Sub, var(x), var(y))),
                            ])),
                            effects: Some(crate::EffectRowExpr::concrete(EffectSet::READ)),
                            span,
                        }),
                        else_ty: Box::new(TypeExpr::Qualified {
                            module: syms.intern("unavailable"), name: syms.intern("Missing"), span,
                        }),
                        span,
                    }),
                    span,
                },
            },
            TypeFunctionDef {
                name: syms.intern("private-helper"),
                params: vec![param(helper_t, Type), param(helper_n, I64)],
                body: TypeExpr::If {
                    condition: constant(op(TypeConstOp::Eq, var(helper_n), constant(Const::Int(0)))),
                    then_ty: Box::new(named(helper_t)),
                    else_ty: Box::new(app(TypeExpr::TypeFn(1, span), vec![
                        named(helper_t), value(op(TypeConstOp::Sub, var(helper_n), constant(Const::Int(1)))),
                    ])),
                    span,
                },
                span,
            },
        ];
        interface.exports.push((public, InterfaceBinding::TypeFunction(0)));
        interface
    }

    #[test]
    fn type_function_wire_is_canonical_across_local_keys_and_resolves_after_decode() {
        let mut producer = SymbolInterner::new();
        let bytes = alias_interface(&mut producer, 13).encode(&producer).unwrap();
        let mut other = SymbolInterner::new();
        other.intern("different-interner-order");
        assert_eq!(bytes, alias_interface(&mut other, 77).encode(&other).unwrap());

        let mut consumer = SymbolInterner::new();
        let decoded = CompilationInterface::decode(&bytes, &mut consumer).unwrap();
        assert_eq!(bytes, decoded.encode(&consumer).unwrap());
        assert_eq!(consumer.resolve(decoded.type_functions[1].name), "private-helper");
        assert_eq!(decoded.type_functions[0].span, Span::DUMMY);
        assert_eq!(decoded.type_functions[0].body.span(), Span::DUMMY);
        let Some((_, InterfaceBinding::TypeFunction(index))) = decoded.exports.last() else {
            panic!("expected a public type function");
        };
        let span = Span::DUMMY;
        let arg = |kind| TypeExpr::Value(TypeConstExpr { kind, span });
        let call = TypeExpr::App(Box::new(TypeExpr::TypeFn(*index, span)), vec![
            TypeExpr::Named(consumer.intern("Bool"), span), arg(Const::Int(5)), arg(Const::Bool(true)),
        ], span);
        let mut diags = DiagnosticBag::new();
        let actual = TypeResolutionCache::default()
            .resolve(&call, &[], &decoded.types, &decoded.type_functions, &consumer, &mut diags);
        assert!(!diags.has_errors(), "{diags:?}");
        assert_eq!(actual, Type::Fn {
            params: vec![
                Type::Bool,
                Type::Array { elem: Box::new(Type::Bool), len: 7 },
                Type::Named { def: TypeId(2), args: vec![] },
            ],
            arity: FnArity { optional: 1, keys: vec![consumer.intern("extra")], nullable_payloads: Vec::new() },
            rest: Some(Box::new(Type::Bool)),
            ret: Box::new(Type::Bool),
            effects: EffectRow::concrete(EffectSet::READ),
        });
    }

    fn frame(payload: &mut Vec<u8>) {
        let checksum = Fingerprint::hash_bytes(payload);
        payload.extend_from_slice(&checksum.0);
    }

    fn empty_nominal_frame() -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        write_str(&mut out, "sample");
        write_str(&mut out, TargetTriple::LinuxX86_64.triple_str());
        out.push(0); // module initializer
        out.push(0); // concurrency_required
        out.extend_from_slice(&0u32.to_le_bytes()); // nominal count
        out
    }

    fn value_frame(ty: &[u8], effect_bits: u16) -> Vec<u8> {
        let mut out = empty_nominal_frame();
        out.extend_from_slice(&0u32.to_le_bytes()); // type function count
        out.extend_from_slice(&0u32.to_le_bytes()); // protocol count
        out.extend_from_slice(&0u32.to_le_bytes()); // protocol impl count
        out.extend_from_slice(&1u32.to_le_bytes()); // export count
        write_str(&mut out, "public");
        out.push(0); // value
        write_str(&mut out, "sample");
        write_str(&mut out, "value");
        out.extend_from_slice(ty);
        out.extend_from_slice(&effect_bits.to_le_bytes());
        out.push(0); // no direct entry
        frame(&mut out);
        out
    }

    #[test]
    fn checksummed_malformed_types_are_not_accepted() {
        let mut syms = SymbolInterner::new();
        let mut nesting = vec![14; MAX_DEPTH];
        nesting.push(1);
        for (ty, effects, expected) in [
            (&[255][..], 0, "type tag"),
            (&[4, 255], 0, "type discriminant"),
            (&[29, 0, 0, 0, 0], 0, "generic parameter"),
            (&[27, 0, 0, 0, 0, 0, 0, 0, 0], 0, "nominal ID"),
            (&[26, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], 0, "callable arity"),
            (&[26, 255, 255, 255, 255], 0, "entry count"),
            (&[1], 0x8000, "effect bits"),
            (&nesting, 0, "nesting limit"),
        ] {
            let error = CompilationInterface::decode(&value_frame(ty, effects), &mut syms).unwrap_err();
            assert!(error.contains(expected), "{error}");
        }
    }

    fn type_function_payload(kinds: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = empty_nominal_frame();
        out.extend_from_slice(&1u32.to_le_bytes()); // type function count
        write_str(&mut out, "Alias");
        out.extend_from_slice(&(kinds.len() as u32).to_le_bytes());
        out.extend_from_slice(kinds);
        out.extend_from_slice(body);
        out.extend_from_slice(&0u32.to_le_bytes()); // protocol count
        out.extend_from_slice(&0u32.to_le_bytes()); // protocol impl count
        out
    }

    #[test]
    fn checksummed_malformed_type_function_references_are_rejected() {
        let mut syms = SymbolInterner::new();
        for (kinds, body, expected) in [
            (&[][..], &[3, 1, 0, 0, 0][..], "type function ID"), // one function, index 1
            (&[1], &[1, 0, 0, 0, 0], "local reference kind"), // I64 parameter used as a type
            (&[0], &[5, 2, 0, 0, 0, 0], "local reference kind"), // type parameter used as a value
            (&[], &[7, 1, 0, 0, 0, 2, 0, 0, 0, 0], "unbound local reference"), // let RHS references its own binder
            (
                &[],
                &[6, 1, 1, 7, 1, 0, 0, 0, 1, 1, 3, 0, 0, 0, 0, 5, 2, 0, 0, 0, 0],
                "unbound local reference", // an `if` sibling cannot see an expired let binder
            ),
        ] {
            let mut payload = type_function_payload(kinds, body);
            payload.extend_from_slice(&0u32.to_le_bytes()); // exports
            frame(&mut payload);
            let error = CompilationInterface::decode(&payload, &mut syms).unwrap_err();
            assert!(error.contains(expected), "{error}");
        }

        let mut payload = type_function_payload(&[], &[3, 0, 0, 0, 0]);
        payload.extend_from_slice(&1u32.to_le_bytes()); // exports
        write_str(&mut payload, "Alias");
        payload.push(6); // type function export
        payload.extend_from_slice(&1u32.to_le_bytes()); // out-of-range index
        frame(&mut payload);
        let error = CompilationInterface::decode(&payload, &mut syms).unwrap_err();
        assert!(error.contains("type function ID"), "{error}");
    }

    #[test]
    fn raw_entry_must_use_the_call_shapes_presence_and_rest_slots() {
        let mut syms = SymbolInterner::new();
        let mut interface = interface(&mut syms);
        let InterfaceBinding::Value { signature, .. } = &mut interface.exports[0].1 else {
            panic!("expected a reexported direct entry");
        };
        signature.entry.as_mut().unwrap().params.swap(1, 3);
        assert!(interface.encode(&syms).unwrap_err().contains("does not match callable type"));
    }

    #[test]
    fn malformed_exports_and_interface_envelopes_are_rejected() {
        let mut syms = SymbolInterner::new();
        let mut interface = interface(&mut syms);
        let bytes = interface.encode(&syms).unwrap();

        let mut corrupt = bytes.clone();
        corrupt[MAGIC.len()] ^= 1;
        assert!(CompilationInterface::decode(&corrupt, &mut syms).unwrap_err().contains("checksum"));

        let mut payload = bytes[..bytes.len() - CHECKSUM_LEN].to_vec();
        // The final declaration is a variant export; its recorded arity is
        // corrupt even though the artifact itself has a valid checksum.
        *payload.last_mut().unwrap() = 1;
        frame(&mut payload);
        assert!(CompilationInterface::decode(&payload, &mut syms).unwrap_err().contains("variant export"));

        interface.exports.push((syms.intern("bad-setter"), InterfaceBinding::FieldSet(TypeId(2), 0)));
        assert!(interface.encode(&syms).unwrap_err().contains("record or variant export"));

        let _ = interface.exports.pop();
        interface.types[1].identity = interface.types[0].identity;
        assert!(interface.encode(&syms).unwrap_err().contains("duplicate .fli nominal identity"));
    }
}
