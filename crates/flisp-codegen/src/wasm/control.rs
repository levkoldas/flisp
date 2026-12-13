use super::{
    BOX_NAME, BOX_REF, BOX_TYPE, BOX_WORD, CALL_REF, Composite, END, EQREF, F32, F64,
    FunctionEmitter, GET, I32, I64, REF_AS_NON_NULL, REF_CAST, RelocKind, Result, SET, STRUCT_GET,
    STRUCT_NEW, Type, UNREACHABLE, ValueId, WasmType, compatible, index, int_const, uleb,
};
use super::callables::{CallParam, CallShape};

impl FunctionEmitter<'_, '_> {
    fn box_heap(&mut self) -> usize { self.types.intern(Composite::AnyBox) }

    fn dynamic_tag(&mut self, ty: &Type) -> u16 {
        let (contract, effects) = self.types.dynamic_contract(ty);
        let global = self.globals.dynamic_type(contract);
        self.out.push(0x23); // global.get
        self.reloc_index(RelocKind::Global, global);
        effects
    }

    pub(super) fn box_value(&mut self, value: ValueId) -> Result<()> {
        let ty = self.value(value)?.ty;
        if *ty == Type::Never {
            self.out.push(UNREACHABLE);
            return Ok(());
        }
        let repr = self.types.repr(ty)?;
        let effects = self.dynamic_tag(ty);
        if effects != 0 {
            int_const(self.out, I64, i64::from(effects));
            self.out.push(0x84); // i64.or
        }
        match repr {
            Some(WasmType::Ref(_)) => {
                int_const(self.out, I64, 0);
                self.get(value)?;
            }
            Some(WasmType::Scalar(bits)) => {
                self.get(value)?;
                match bits {
                    I32 => self.out.push(0xad), // i64.extend_i32_u
                    I64 => {}
                    F32 => self.out.extend([0xbc, 0xad]), // reinterpret, extend
                    F64 => self.out.push(0xbd), // i64.reinterpret_f64
                    _ => unreachable!("invalid scalar representation"),
                }
                self.out.extend([0xd0, EQREF]); // ref.null eq
            }
            None if *ty == Type::Unit => {
                int_const(self.out, I64, 0);
                self.out.extend([0xd0, EQREF]);
            }
            _ => return Err("cannot box an uninhabited value or an internal Wasm argument".into()),
        }
        let name = self.types.type_name(ty);
        let name_global = self.globals.literal(name, self.types)?;
        self.out.push(0x23);
        self.reloc_index(RelocKind::Global, name_global);
        self.out.push(REF_AS_NON_NULL);
        let heap = self.box_heap();
        self.gc_index(STRUCT_NEW, heap);
        Ok(())
    }

    pub(super) fn any_type_name(&mut self, value: ValueId) -> Result<()> {
        self.expect(value, &Type::Any)?;
        let box_heap = self.box_heap();
        let str_heap = self.types.string_heap();
        self.get(value)?;
        self.struct_field(STRUCT_GET, box_heap, BOX_NAME);
        self.out.extend([super::GC, REF_CAST]);
        self.reloc_index(RelocKind::TypeSigned, str_heap);
        Ok(())
    }

    // Same nominal/structural identity, and no effect outside the expected
    // upper bound. Keeping the effect bits separate avoids widening the boxed
    // function when the first observer asks for a less precise signature.
    fn mismatch(&mut self, ty: &Type) {
        let heap = self.box_heap();
        self.struct_field(STRUCT_GET, heap, BOX_TYPE);
        let effects = self.dynamic_tag(ty);
        self.out.push(0x85); // i64.xor
        if effects != 0 {
            int_const(self.out, I64, !i64::from(effects));
            self.out.push(0x83); // i64.and
        }
        self.out.extend([0x50, 0x45]); // i64.eqz; i32.eqz
    }

    // The caller has established the exact private type contract.
    fn unbox(&mut self, ty: &Type) -> Result<()> {
        let heap = self.box_heap();
        match self.types.repr(ty)? {
            Some(WasmType::Ref(target)) => {
                self.struct_field(STRUCT_GET, heap, BOX_REF);
                self.out.extend([super::GC, REF_CAST]);
                self.reloc_index(RelocKind::TypeSigned, target);
            }
            Some(WasmType::Scalar(bits)) => {
                self.struct_field(STRUCT_GET, heap, BOX_WORD);
                match bits {
                    I32 => self.out.push(0xa7), // i32.wrap_i64
                    I64 => {}
                    F32 => self.out.extend([0xa7, 0xbe]), // wrap, reinterpret
                    F64 => self.out.push(0xbf), // f64.reinterpret_i64
                    _ => unreachable!("invalid scalar representation"),
                }
            }
            None if *ty == Type::Unit => self.out.push(0x1a), // drop the box
            None if *ty == Type::Never => self.out.extend([0x1a, UNREACHABLE]),
            _ => return Err("cannot unbox an uninhabited value or an internal Wasm argument".into()),
        }
        Ok(())
    }

    pub(super) fn raise_string_if(&mut self, push_text: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        // Engine traps are not catchable by Flisp. Branch without allocations
        // on the fast path, and emit an ordinary String payload on failure.
        // https://webassembly.github.io/spec/core/exec/instructions.html#control-instructions
        self.out.extend([0x04, super::EMPTY]); // if
        self.dynamic_tag(&Type::String);
        int_const(self.out, I64, 0);
        push_text(self)?;
        let name_global = self.globals.literal("String", self.types)?;
        self.out.push(0x23);
        self.reloc_index(RelocKind::Global, name_global);
        self.out.push(REF_AS_NON_NULL);
        let heap = self.box_heap();
        self.gc_index(STRUCT_NEW, heap);
        self.throw_exception();
        self.out.push(END);
        Ok(())
    }

    pub(super) fn raise_text_if(&mut self, text: &'static str) -> Result<()> {
        self.raise_string_if(|this| {
            let global = this.globals.literal(text, this.types)?;
            this.out.push(0x23);
            this.reloc_index(RelocKind::Global, global);
            this.out.push(REF_AS_NON_NULL);
            Ok(())
        })
    }

    pub(super) fn raise_numeric_if(
        &mut self, error: super::NumericError, push_args: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        self.raise_string_if(|this| {
            push_args(this)?;
            let formatter = this.funcs.numeric_error(error, this.types, this.globals)?;
            this.out.push(super::CALL);
            this.reloc_index(RelocKind::Function, formatter);
            Ok(())
        })
    }

    pub(super) fn raise_bounds_if(
        &mut self, subscript: ValueId, length: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        self.raise_numeric_if(super::NumericError::Bounds, |this| {
            this.get(subscript)?;
            length(this)?;
            this.out.push(0xad); // i64.extend_i32_u
            Ok(())
        })
    }

    pub(super) fn expect_box(&mut self, value: ValueId, ty: &Type) -> Result<()> {
        self.expect(value, &Type::Any)?;
        self.get(value)?;
        self.mismatch(ty);
        self.raise_text_if("dynamic type mismatch")?;
        self.get(value)?;
        self.unbox(ty)
    }

    // fromDynamic-style typed option; construct the same concrete sum as
    // source Some/None, including the zero-width Unit payload.
    // https://hackage.haskell.org/package/base/docs/Data-Dynamic.html
    pub(super) fn try_cast(&mut self, value: ValueId, target: &Type, result: &Type) -> Result<()> {
        self.expect(value, &Type::Any)?;
        let id = super::named(result)?;
        let (heap, super::Layout::Sum { fields, .. }) = self.types.layout(id)? else {
            return Err("try-cast must produce an Option sum type".into());
        };
        let field = match fields.as_slice() {
            [] if *target == Type::Unit => None,
            [kind] => Some(*kind),
            _ => return Err("try-cast has an invalid Option payload layout".into()),
        };
        self.get(value)?;
        self.mismatch(target);
        self.out.push(0x04); // if (result (ref Option))
        self.block_type(Some(WasmType::Ref(heap)));
        int_const(self.out, I32, 0);
        if let Some(kind) = field {
            super::default_value(self.out, self.relocations.as_deref_mut(), kind);
        }
        self.gc_index(STRUCT_NEW, heap);
        self.out.push(0x05); // else
        int_const(self.out, I32, 1);
        if field.is_some() {
            self.get(value)?;
            self.unbox(target)?;
        }
        self.gc_index(STRUCT_NEW, heap);
        self.out.push(END);
        Ok(())
    }

    fn exception_tag(&mut self) {
        let heap = self.box_heap();
        let signature = self.types.intern(Composite::Function { params: vec![WasmType::Ref(heap)], result: None });
        if self.relocations.is_some() {
            self.reloc_index(RelocKind::ExceptionTag, signature);
        } else {
            self.globals.exception_signature = Some(signature);
            self.out.push(0);
        }
    }

    pub(super) fn throw_exception(&mut self) {
        self.out.push(0x08); // throw
        self.exception_tag();
    }

    fn block_type(&mut self, result: Option<WasmType>) {
        match result {
            Some(WasmType::Scalar(bits)) => self.out.push(bits),
            Some(ref_ty @ (WasmType::Ref(_) | WasmType::NullableRef(_) | WasmType::Struct)) => {
                // Concrete reference results (`0x64 ht`) are multi-byte and
                // must use a function type index in `blocktype` (s33) for
                // spec compliance and V8 `try_table` decoding.
                let sig = self.types.intern(Composite::Function {
                    params: Vec::new(),
                    result: Some(ref_ty),
                });
                self.reloc_index(RelocKind::TypeSigned, sig);
            }
            None => self.out.push(super::EMPTY),
        }
    }

    pub(super) fn try_catch(&mut self, body: ValueId, handler: ValueId, error: &Type, result: &Type) -> Result<()> {
        let local = self.caught.expect("exception scratch slot was declared");
        let shape = CallShape::new(self.value(handler)?.ty)?;
        let defs = self.types.definitions();
        if shape.len() != 1 || !matches!(shape.params().next(), Some(CallParam::Value(ty)) if compatible(ty, error, defs))
            || (*shape.result != Type::Never && !compatible(shape.result, result, defs))
        {
            return Err("exception handler has an incompatible call contract".into());
        }
        let (handler_heap, signature) = self.types.callable(&shape)?;
        let result_repr = self.types.repr(result)?;
        let payload = WasmType::Ref(self.box_heap());
        // Normal completion branches straight out of the outer result block.
        // Keep `try_table`'s own blocktype empty (`0x40`): it never falls
        // through, and V8's `try_table` decoder misparses multi-byte `s33`
        // type-index blocktypes (`>= 64`).
        // https://bytecodealliance.org/articles/wasmtime-exceptions
        self.out.push(0x02);
        self.block_type(result_repr);
        self.out.push(0x02);
        self.block_type(Some(payload));
        self.out.extend([0x1f, super::EMPTY]); // try_table (empty blocktype)
        self.out.extend([1, 0]); // one clause, catch (not catch_ref)
        self.exception_tag();
        uleb(self.out, 0); // payload block
        self.call_indirect(body, &[], result, false)?;
        self.out.extend([0x0c, 2, END, 0x00, END]); // normal result bypasses handler
        index(self.out, SET, local);
        if *error != Type::Any {
            index(self.out, GET, local);
            self.mismatch(error);
            self.out.extend([0x04, super::EMPTY]); // if
            index(self.out, GET, local);
            self.out.push(REF_AS_NON_NULL);
            self.throw_exception();
            self.out.push(END);
        }
        self.get(handler)?; // hidden environment parameter
        if *error != Type::Unit {
            index(self.out, GET, local);
            if *error == Type::Any {
                self.out.push(REF_AS_NON_NULL);
            } else {
                self.unbox(error)?;
            }
        }
        self.get(handler)?;
        self.struct_field(STRUCT_GET, handler_heap, super::CODE_FIELD);
        self.out.push(CALL_REF);
        self.reloc_index(RelocKind::TypeUnsigned, signature);
        if *shape.result == Type::Never {
            self.out.push(UNREACHABLE);
        }
        self.out.push(END);
        if *result == Type::Never { self.out.push(UNREACHABLE); }
        Ok(())
    }
}
