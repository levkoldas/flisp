use super::{
    CALL_REF, CODE_FIELD, ClosureLayout, Composite, Field, FunctionEmitter, GC, GET, REF_AS_NON_NULL,
    REF_CAST, REF_FUNC, RETURN_CALL, RETURN_CALL_REF, RelocKind, Result, STRUCT_GET, STRUCT_NEW,
    STRUCT_SET, Type, UNREACHABLE, ValueId, WasmType, default_value, index, struct_get,
};
use flisp_ir::{FuncId, SsaFunction, TypeDef};

// The checker elaborates default-presence slots and the packed rest buffer before SSA.
pub(super) struct CallShape<'a> {
    required: &'a [Type],
    optional: &'a [Type],
    rest: Option<&'a Type>,
    keys: &'a [Type],
    nullable_payloads: &'a [u32],
    pub result: &'a Type,
}

#[derive(Clone, Copy)]
pub(super) enum CallParam<'a> { Value(&'a Type), Optional(&'a Type), Rest(&'a Type) }

impl<'a> CallShape<'a> {
    pub fn new(ty: &'a Type) -> Result<Self> {
        let Type::Fn { params, arity, rest, ret, .. } = ty else {
            return Err(format!("expected a concrete Fn type, got {ty:?}"));
        };
        let (positional, keys) = params.split_at(params.len() - arity.keys.len());
        let (required, optional) = positional.split_at(positional.len() - arity.optional);
        Ok(Self {
            required,
            optional,
            rest: rest.as_deref(),
            keys,
            nullable_payloads: &arity.nullable_payloads,
            result: ret,
        })
    }

    pub fn len(&self) -> usize {
        self.required.len() + 2 * (self.optional.len() + self.keys.len()) + usize::from(self.rest.is_some())
    }

    pub fn params(&self) -> impl Iterator<Item = CallParam<'a>> + '_ {
        let default = |ty: &'a Type| [CallParam::Value(&Type::Bool), CallParam::Optional(ty)];
        let nullable = self.nullable_payloads;
        self.required.iter().enumerate().map(move |(i, ty)| {
            if nullable.contains(&(i as u32)) {
                CallParam::Optional(ty)
            } else {
                CallParam::Value(ty)
            }
        })
            .chain(self.optional.iter().flat_map(default))
            .chain(self.rest.map(CallParam::Rest))
            .chain(self.keys.iter().flat_map(default))
    }
}

impl CallParam<'_> {
    fn accepts(self, ty: &Type, defs: &[TypeDef]) -> bool {
        match self {
            Self::Value(expected) | Self::Optional(expected) => compatible(ty, expected, defs),
            Self::Rest(elem) => matches!(ty, Type::Buffer(actual) if compatible(actual.as_ref(), elem, defs)),
        }
    }
}

impl FunctionEmitter<'_, '_> {
    pub(super) fn call_indirect(&mut self, callee: ValueId, args: &[ValueId], result: &Type, tail: bool) -> Result<()> {
        let ty = self.value(callee)?.ty;
        let shape = CallShape::new(ty)?;
        let never = *shape.result == Type::Never;
        if !never && !compatible(shape.result, result, self.types.definitions()) {
            return Err(format!("indirect call returns {:?}, expected {result:?}", shape.result));
        }
        if args.len() != shape.len() {
            return Err(format!("indirect call passes {} arguments, expected {}", args.len(), shape.len()));
        }
        let (heap, signature) = self.types.callable(&shape)?;
        self.get(callee)?; // the closure itself is the private environment
        for (&arg, param) in args.iter().zip(shape.params()) {
            let val = self.value(arg)?;
            if !param.accepts(val.ty, self.types.definitions()) { return Err(format!("invalid indirect call argument type {:?}", val.ty)); }
            if matches!(param, CallParam::Optional(_)) {
                if val.null {
                    if let Some(repr) = self.types.repr(val.ty)? {
                        default_value(self.out, self.relocations.as_deref_mut(), repr);
                    }
                } else if val.nullable_param {
                    if let Some(local) = val.local {
                        index(self.out, GET, local);
                    }
                } else {
                    self.get(arg)?;
                }
            } else {
                self.get(arg)?;
            }
        }
        self.get(callee)?;
        self.struct_field(STRUCT_GET, heap, CODE_FIELD);
        if tail && never && self.relocations.is_some() {
            self.out.push(RETURN_CALL_REF);
            self.reloc_index(RelocKind::NeverCallRef, signature);
        } else if tail && never && let Some(result) = self.wasm_result {
            let bridge = self.funcs.never_bridge(signature, result, &shape, self.types)?;
            index(self.out, RETURN_CALL, bridge);
        } else {
            self.out.push(if tail { RETURN_CALL_REF } else { CALL_REF });
            self.reloc_index(RelocKind::TypeUnsigned, signature);
            if never && !tail { self.out.push(UNREACHABLE); }
        }
        Ok(())
    }

    pub(super) fn make_closure(&mut self, id: FuncId, captures: &[ValueId], ty: &Type, result: ValueId) -> Result<()> {
        let (function, target) = self.funcs.intern(id, None)?;
        if !target.is_closure_fn { return Err("MakeClosure requires a lifted closure entry".into()); }
        if !self.funcs.closures.contains_key(&id) {
            let (parent, signature, _) = self.callable_entry(target, ty)?;
            let mut slots = Vec::with_capacity(captures.len());
            let mut fields = Vec::new();
            for &id in captures {
                let value = self.value(id)?;
                slots.push(self.types.storage_field(value.ty)?.map(|ty| {
                    let slot = fields.len() + 1;
                    let field = Field {
                        ty, mutable: value.null, nullable: value.null && matches!(ty, WasmType::Ref(_)),
                    };
                    fields.push(field);
                    (slot, field, value.ty)
                }));
            }
            let heap = if fields.is_empty() { parent } else {
                self.types.intern(Composite::Closure { parent, signature, captures: fields })
            };
            self.funcs.closures.insert(id, ClosureLayout { heap, slots });
        }
        let heap = self.funcs.closures[&id].heap;
        self.ref_func(function);
        let mut recursive = false;
        for (ordinal, &value) in captures.iter().enumerate() {
            let missing = self.value(value)?.null;
            recursive |= missing;
            if let Some((_, field, _)) = self.funcs.closures[&id].slots[ordinal] {
                if missing {
                    default_value(self.out, self.relocations.as_deref_mut(), field.ty);
                } else {
                    self.get(value)?;
                }
            }
        }
        if recursive { self.closure_sites.insert(result, id); }
        self.gc_index(STRUCT_NEW, heap);
        Ok(())
    }

    fn callable_entry(&mut self, target: &SsaFunction, ty: &Type) -> Result<(usize, usize, usize)> {
        let shape = CallShape::new(ty)?;
        let target_params = &target.params[usize::from(target.is_closure_fn)..];
        let defs = self.types.definitions();
        if shape.len() != target_params.len()
            || !shape.params().zip(target_params).all(|(param, (_, ty))| param.accepts(ty, defs))
            || !compatible(shape.result, &target.ret_ty, defs)
        {
            return Err(format!("function value type {ty:?} does not match entry '{}'", target.name));
        }
        let (params, result) = self.types.signature(target, true)?;
        let count = params.len();
        let signature = self.types.intern(Composite::Function { params, result });
        let heap = self.types.intern(Composite::Callable(signature));
        Ok((heap, signature, count))
    }

    pub(super) fn function_value(&mut self, id: FuncId, ty: &Type) -> Result<()> {
        let (heap, wrapper) = if let Some(&(heap, wrapper)) = self.funcs.wrappers.get(&id) {
            (heap, wrapper)
        } else {
            let (direct, target) = self.funcs.intern(id, None)?;
            if target.is_closure_fn { return Err("FuncRef requires a direct entry".into()); }
            let (heap, signature, params) = self.callable_entry(target, ty)?;
            let wrapper = self.funcs.pending.len();
            self.funcs.pending.push(super::Pending::Wrapper { direct, signature, params });
            self.funcs.wrappers.insert(id, (heap, wrapper));
            (heap, wrapper)
        };
        self.ref_func(wrapper);
        self.gc_index(STRUCT_NEW, heap);
        Ok(())
    }

    fn ref_func(&mut self, function: usize) {
        self.out.push(REF_FUNC);
        self.reloc_index(RelocKind::FuncRef, function);
    }

    pub(super) fn cast_ref(&mut self, heap: usize) {
        self.out.extend([GC, REF_CAST]);
        self.reloc_index(RelocKind::TypeSigned, heap);
    }

    pub(super) fn load_capture(&mut self, env: ValueId, ordinal: usize, ty: &Type) -> Result<()> {
        if !self.func.is_closure_fn || self.func.params[0].0 != env {
            return Err("LoadCapture requires the lifted entry's environment".into());
        }
        let layout = self.funcs.closures.get(&self.func.id).ok_or("missing closure layout")?;
        let heap = layout.heap;
        let slot = layout.slots.get(ordinal).copied().ok_or("invalid closure capture ordinal")?;
        if let Some((slot, field, capture_ty)) = slot {
            if !compatible(ty, capture_ty, self.types.definitions()) { return Err("closure capture type mismatch".into()); }
            index(self.out, GET, self.environment.expect("non-erased capture has an environment local"));
            self.struct_field(struct_get(ty), heap, slot);
            if field.nullable { self.out.push(REF_AS_NON_NULL); }
        } else if *ty != Type::Unit {
            return Err("closure capture type mismatch".into());
        }
        Ok(())
    }

    pub(super) fn patch_capture(&mut self, closure: ValueId, ordinal: usize, value: ValueId) -> Result<()> {
        let id = self.closure_sites.get(&closure).ok_or("PatchClosureCapture requires a local closure allocation")?;
        let layout = &self.funcs.closures[id];
        let heap = layout.heap;
        let slot = layout.slots.get(ordinal).copied().ok_or("invalid recursive closure capture ordinal")?;
        let Some((slot, field, ty)) = slot else { return self.expect(value, &Type::Unit) };
        if !field.mutable { return Err("cannot patch an immutable closure capture".into()); }
        self.expect(value, ty)?;
        self.get(closure)?;
        self.cast_ref(heap);
        self.get(value)?;
        self.struct_field(STRUCT_SET, heap, slot);
        Ok(())
    }
}

// WasmGC ABI compatibility: non-`Capture` effects and effect variables are erased
// at the WasmGC representation boundary, while nominal identities match via `abi_identity`.
pub(super) fn compatible(actual: &Type, expected: &Type, defs: &[TypeDef]) -> bool {
    if actual == expected {
        return true;
    }
    match (actual, expected) {
        (Type::Fn { params: ap, arity: aa, rest: ar, ret: at, .. },
         Type::Fn { params: ep, arity: ea, rest: er, ret: et, .. }) =>
            aa == ea
                && ap.len() == ep.len()
                && ap.iter().zip(ep).all(|(a, e)| compatible(a, e, defs))
                && match (ar, er) {
                    (Some(a), Some(e)) => compatible(a, e, defs),
                    (None, None) => true,
                    _ => false,
                }
                && compatible(at, et, defs),
        (Type::Named { def: d1, args: a1 }, Type::Named { def: d2, args: a2 })
            if a1.is_empty() && a2.is_empty() =>
        {
            match (defs.get(d1.0 as usize), defs.get(d2.0 as usize)) {
                (Some(td1), Some(td2)) => td1.abi_identity == td2.abi_identity,
                _ => d1 == d2,
            }
        }
        (Type::Cell(a), Type::Cell(e))
        | (Type::Buffer(a), Type::Buffer(e))
        | (Type::Slice(a), Type::Slice(e))
        | (Type::ReadSlice(a), Type::ReadSlice(e))
        | (Type::FrozenBuffer(a), Type::FrozenBuffer(e))
        | (Type::Continuation(a), Type::Continuation(e))
        | (Type::Channel(a), Type::Channel(e))
        | (Type::Task(a), Type::Task(e)) => compatible(a, e, defs),
        (Type::Array { elem: a, len: la }, Type::Array { elem: e, len: le }) => {
            la == le && compatible(a, e, defs)
        }
        (Type::ScratchSlice { elem: a, .. }, Type::ScratchSlice { elem: e, .. }) => {
            compatible(a, e, defs)
        }
        _ => false,
    }
}
