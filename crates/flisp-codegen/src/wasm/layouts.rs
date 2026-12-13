use super::{F32, F64, I8_FIELD, I16_FIELD, I32, Result, WasmType, int_repr};
use super::callables::{CallParam, CallShape};
use super::types::{Composite, Field, NominalType, TypeTable};
use flisp_common::{EffectRow, Fingerprint, Sha256, SymbolInterner};
use flisp_ir::{FloatWidth, IntWidth, SsaFunction, Type, TypeDef, TypeDefKind, TypeId};
use std::collections::HashMap;

pub(super) struct Types<'a> {
    pub table: TypeTable,
    definitions: &'a [TypeDef],
    symbols: &'a SymbolInterner,
    nominal: HashMap<Fingerprint, Nominal>,
    // Layout discovery queues nominal declarations rather than descending the
    // definition graph recursively. Provisional indices never reach the emitter.
    pending: Vec<Option<Composite>>,
    pending_ids: HashMap<Composite, usize>,
    pending_defs: Vec<(Fingerprint, TypeId)>,
    aliases: HashMap<Composite, usize>,
}

struct Nominal {
    heap: usize,
    layout: Option<Layout>,
}

pub(super) enum Layout {
    Record(Vec<Option<usize>>),
    Sum {
        slots: HashMap<(usize, Fingerprint), usize>,
        fields: Vec<WasmType>,
        // For each constructor, the (payload slot, argument index) pairs,
        // sorted in physical slot order. Only occupied slots appear here.
        inputs: Vec<Vec<(usize, usize)>>,
    },
}

pub(super) fn concrete_kind(def: &TypeDef) -> Result<&TypeDefKind> {
    let mut kind = &def.kind;
    while let TypeDefKind::Opaque { underlying } = kind {
        kind = underlying.as_deref().ok_or("opaque type has no Wasm runtime layout")?;
    }
    Ok(kind)
}

impl<'a> Types<'a> {
    pub(super) fn type_name(&self, ty: &Type) -> &'a str {
        if let Type::Named { def, .. } = ty
            && let Some(td) = self.definitions.get(def.0 as usize)
        {
            return self.symbols.resolve(td.name);
        }
        flisp_ir::native_type_tag_name(flisp_ir::native_type_tag(ty))
    }

    pub(super) fn new(definitions: &'a [TypeDef], symbols: &'a SymbolInterner) -> Self {
        Self {
            table: TypeTable::default(), definitions, symbols, nominal: HashMap::new(),
            pending: Vec::new(), pending_ids: HashMap::new(), pending_defs: Vec::new(), aliases: HashMap::new(),
        }
    }

    pub(super) fn definitions(&self) -> &'a [TypeDef] {
        self.definitions
    }

    pub(super) fn definition(&self, id: TypeId) -> Result<&'a TypeDef> {
        self.definitions.get(id.0 as usize).filter(|def| def.id == id && def.type_params.is_empty())
            .ok_or_else(|| format!("missing concrete definition for Wasm type #{}", id.0))
    }

    pub(super) fn field_slot_key(&self, ty: &Type) -> Fingerprint {
        let mut h = Sha256::new();
        ty.abi_field_contract(self.definitions, self.symbols, &mut h);
        h.finalize()
    }

    pub(super) fn layout(&mut self, id: TypeId) -> Result<(usize, &Layout)> {
        let key = self.definition(id)?.abi_identity;
        let heap = self.nominal_repr(id)?;
        Ok((heap, self.nominal[&key].layout.as_ref().expect("completed nominal layout")))
    }

    pub(super) fn intern(&mut self, ty: Composite) -> usize {
        if !self.aliases.is_empty() && let Some(&i) = self.aliases.get(&ty) { return i; }
        if self.pending.is_empty() { return self.table.intern(ty); }
        if let Some(&i) = self.table.ids.get(&ty) { return i; }
        *self.pending_ids.entry(ty).or_insert_with_key(|ty| {
            let i = self.table.count + self.pending.len();
            self.pending.push(Some(ty.clone()));
            i
        })
    }

    pub(super) fn signature(&mut self, func: &SsaFunction, env: bool) -> Result<(Vec<WasmType>, Option<WasmType>)> {
        let skip = usize::from(func.is_closure_fn);
        let mut kinds = Vec::with_capacity(func.params.len() - skip + usize::from(env));
        if env { kinds.push(WasmType::Struct); }
        for (i, (_, ty)) in func.params[skip..].iter().enumerate() {
            let optional = func.optional_payload_params.contains(&((skip + i) as u32));
            if let Some(kind) = self.parameter(ty, i)? {
                kinds.push(match kind {
                    WasmType::Ref(id) if optional => WasmType::NullableRef(id),
                    other => other,
                });
            }
        }
        let result = self.repr(&func.ret_ty).map_err(|err| format!("result: {err}"))?;
        Ok((kinds, result))
    }

    fn parameter(&mut self, ty: &Type, i: usize) -> Result<Option<WasmType>> {
        if *ty == Type::Never { return Err(format!("parameter {} cannot inhabit Never", i + 1)); }
        self.repr(ty).map_err(|err| format!("parameter {}: {err}", i + 1))
    }

    pub(super) fn callable_signature(&mut self, shape: &CallShape) -> Result<(Vec<WasmType>, Option<WasmType>)> {
        let mut params = Vec::with_capacity(shape.len() + 1);
        params.push(WasmType::Struct);
        for (i, param) in shape.params().enumerate() {
            match param {
                CallParam::Value(ty) => params.extend(self.parameter(ty, i)?),
                CallParam::Optional(ty) => {
                    if let Some(kind) = self.parameter(ty, i)? {
                        params.push(match kind {
                            WasmType::Ref(id) => WasmType::NullableRef(id),
                            other => other,
                        });
                    }
                }
                CallParam::Rest(elem) => params.push(self.array_repr(elem)?),
            }
        }
        let result = self.repr(shape.result).map_err(|err| format!("result: {err}"))?;
        Ok((params, result))
    }

    pub(super) fn callable(&mut self, shape: &CallShape) -> Result<(usize, usize)> {
        let (params, result) = self.callable_signature(shape)?;
        let signature = self.intern(Composite::Function { params, result });
        Ok((self.intern(Composite::Callable(signature)), signature))
    }

    pub(super) fn repr(&mut self, ty: &Type) -> Result<Option<WasmType>> {
        let kind = match ty {
            Type::Unit | Type::Never => return Ok(None),
            Type::Bool | Type::Char => I32,
            Type::Int(w) => int_repr(*w),
            Type::Handle(_) => super::I64,
            Type::Float(FloatWidth::F32) => F32,
            Type::Float(FloatWidth::F64) => F64,
            Type::Array { elem, len } => {
                if u32::try_from(*len).is_err() {
                    return Err(format!("array length {len} exceeds the Wasm GC u32 limit"));
                }
                // Length and signedness are Flisp properties, not storage types.
                return self.array_repr(elem).map(Some);
            }
            Type::Buffer(elem) | Type::FrozenBuffer(elem) | Type::ScratchSlice { elem, .. } => {
                return self.array_repr(elem).map(Some);
            }
            Type::String => return Ok(Some(WasmType::Ref(self.string_heap()))),
            Type::BigInt => return Ok(Some(WasmType::Ref(self.bigint_heap()))),
            Type::Any => return Ok(Some(WasmType::Ref(self.intern(Composite::AnyBox)))),
            Type::Slice(elem) | Type::ReadSlice(elem) => return self.view_repr(elem).map(|id| Some(WasmType::Ref(id))),
            Type::Cell(elem) => {
                let field = self.storage_field(elem)?;
                return Ok(Some(WasmType::Ref(self.intern(Composite::Cell(field)))));
            }
            Type::Fn { .. } => return self.callable(&CallShape::new(ty)?).map(|(heap, _)| Some(WasmType::Ref(heap))),
            Type::Named { def, args } if args.is_empty() => return self.nominal_repr(*def).map(|id| Some(WasmType::Ref(id))),
            _ => return Err(format!("unsupported type {ty:?}; no runtime representation in Wasm")),
        };
        Ok(Some(WasmType::Scalar(kind)))
    }

    pub(super) fn string_heap(&mut self) -> usize {
        self.intern(Composite::Array(WasmType::Scalar(I8_FIELD)))
    }

    pub(super) fn bigint_limbs_heap(&mut self) -> usize {
        self.intern(Composite::Array(WasmType::Scalar(I32)))
    }

    pub(super) fn bigint_heap(&mut self) -> usize {
        let limbs = self.bigint_limbs_heap();
        self.intern(Composite::BigInt(limbs))
    }

    pub(super) fn dynamic_contract(&self, ty: &Type) -> (Fingerprint, u16) {
        match ty {
            Type::Fn { .. } => {
                let mut normalized = ty.clone();
                let Type::Fn { effects, .. } = &mut normalized else { unreachable!() };
                let mask = effects.upper_bound().bits();
                *effects = EffectRow::pure();
                (normalized.linkage_contract(self.definitions, self.symbols), mask)
            }
            _ => (ty.linkage_contract(self.definitions, self.symbols), 0),
        }
    }

    pub(super) fn array_repr(&mut self, elem: &Type) -> Result<WasmType> {
        let field = self.storage_field(elem)?.unwrap_or(WasmType::Scalar(I8_FIELD));
        Ok(WasmType::Ref(self.intern(Composite::Array(field))))
    }

    pub(super) fn view_repr(&mut self, elem: &Type) -> Result<usize> {
        let WasmType::Ref(owner) = self.array_repr(elem)? else { unreachable!() };
        Ok(self.intern(Composite::View(owner)))
    }

    pub(super) fn storage_field(&mut self, ty: &Type) -> Result<Option<WasmType>> {
        match ty {
            Type::Int(IntWidth::I8 | IntWidth::U8) => Ok(Some(WasmType::Scalar(I8_FIELD))),
            Type::Int(IntWidth::I16 | IntWidth::U16) => Ok(Some(WasmType::Scalar(I16_FIELD))),
            Type::Never => Err("Never cannot be stored in a Wasm field".into()),
            _ => self.repr(ty),
        }
    }

    fn nominal_repr(&mut self, id: TypeId) -> Result<usize> {
        let key = self.definition(id)?.abi_identity;
        if let Some(entry) = self.nominal.get(&key) { return Ok(entry.heap); }
        let base = self.table.count;
        let heap = base + self.pending.len();
        self.pending.push(None);
        self.pending_defs.push((key, id));
        self.nominal.insert(key, Nominal { heap, layout: None });
        if heap != base { return Ok(heap); }

        let mut i = 0;
        while let Some(&(pending_key, pending_id)) = self.pending_defs.get(i) {
            i += 1;
            let built = self.definition(pending_id).and_then(|def| self.build(def));
            let (ty, layout) = match built {
                Ok(built) => built,
                Err(err) => {
                    for (k, _) in self.pending_defs.drain(..) { self.nominal.remove(&k); }
                    self.pending.clear();
                    self.pending_ids.clear();
                    return Err(err);
                }
            };
            let entry = self.nominal.get_mut(&pending_key).unwrap();
            self.pending[entry.heap - base] = Some(ty);
            entry.layout = Some(layout);
        }
        let indices = self.table.intern_pending(&mut self.pending, &mut self.aliases);
        for (pending_key, _) in self.pending_defs.drain(..) {
            let entry = self.nominal.get_mut(&pending_key).unwrap();
            entry.heap = indices[entry.heap - base];
            if let Some(Layout::Sum { fields, .. }) = &mut entry.layout {
                for field in fields {
                    if let WasmType::Ref(id) = field && *id >= base { *id = indices[*id - base]; }
                }
            }
        }
        self.pending.clear();
        self.pending_ids.clear();
        Ok(self.nominal[&key].heap)
    }

    fn build(&mut self, def: &'a TypeDef) -> Result<(Composite, Layout)> {
        let mut contract = Sha256::new();
        let mut fields = Vec::new();
        let layout = match concrete_kind(def)? {
            TypeDefKind::Record(record) => {
                contract.update(&[0]);
                contract.update_u64(record.fields.len() as u64);
                let mut offsets = Vec::with_capacity(record.fields.len());
                for field in &record.fields {
                    contract.update_str(self.symbols.resolve(field.name));
                    contract.update(&[u8::from(field.mutable)]);
                    self.hash_field(&mut contract, &field.ty);
                    let ty = self.storage_field(&field.ty)?;
                    offsets.push(ty.map(|ty| {
                        let slot = fields.len();
                        fields.push(Field { ty, mutable: field.mutable, nullable: false });
                        slot
                    }));
                }
                Layout::Record(offsets)
            }
            TypeDefKind::Sum(sum) => {
                contract.update(&[1]);
                contract.update_u64(sum.variants.len() as u64);
                fields.push(Field { ty: WasmType::Scalar(I32), mutable: false, nullable: false });
                let mut slots = HashMap::new();
                let mut payload = Vec::new();
                let mut inputs = Vec::with_capacity(sum.variants.len());
                // One GC object carries the immutable tag and typed storage.
                // Variants share slots with the same exact type and ordinal;
                // unused reference slots are null, not extra allocated boxes.
                // The typed IR projects (field ordinal, type) after its tag test.
                for variant in &sum.variants {
                    contract.update_str(self.symbols.resolve(variant.name));
                    contract.update_u32(variant.tag);
                    contract.update_u64(variant.fields.len() as u64);
                    let mut values = Vec::with_capacity(variant.fields.len());
                    for (arg, source_ty) in variant.fields.iter().enumerate() {
                        self.hash_field(&mut contract, source_ty);
                        if let Some(ty) = self.storage_field(source_ty)? {
                            let slot_key = self.field_slot_key(source_ty);
                            let slot = *slots.entry((arg, slot_key)).or_insert_with(|| {
                                let slot = payload.len();
                                payload.push(ty);
                                fields.push(Field { ty, mutable: false, nullable: matches!(ty, WasmType::Ref(_)) });
                                slot
                            });
                            values.push((slot, arg));
                        }
                    }
                    values.sort_unstable_by_key(|&(slot, _)| slot);
                    inputs.push(values);
                }
                Layout::Sum { slots, fields: payload, inputs }
            }
            TypeDefKind::Opaque { .. } => unreachable!(),
        };
        let shape = Composite::Nominal(Box::new(NominalType {
            identity: def.abi_identity, contract: contract.finalize(), fields,
        }));
        Ok((shape, layout))
    }

    fn hash_field(&self, contract: &mut Sha256, ty: &Type) {
        // Include scalar signedness, fixed lengths, nominal ABI identities, and Capture
        // calling-convention bits, while erasing non-Capture effects and effect variables.
        ty.abi_field_contract(self.definitions, self.symbols, contract);
    }
}
