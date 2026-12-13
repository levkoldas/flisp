use super::Expander;
use crate::env::BindingEntry;
use flisp_common::{Span, SymbolId, SymbolInterner};
use flisp_ir::{
    CompilationInterface, FloatWidth, HandleKind, ImportDeclaration, IntWidth, InterfaceBinding,
    InterfaceProtocolDef, ProtocolDef, ProtocolId, ProtocolImpl, ProtocolMethodDef, Type,
    TypeConstExpr, TypeConstExprKind, TypeDef, TypeExpr, TypeId,
};
use flisp_syntax::{ScopeId, Syntax};

fn type_to_type_expr(
    ty: &Type,
    type_param: Option<SymbolId>,
    span: Span,
    syms: &mut SymbolInterner,
) -> TypeExpr {
    let named = |name: &str, syms: &mut SymbolInterner| TypeExpr::Named(syms.intern(name), span);
    let unary = |ctor: &str, inner: &Type, syms: &mut SymbolInterner| {
        TypeExpr::App(
            Box::new(named(ctor, syms)),
            vec![type_to_type_expr(inner, type_param, span, syms)],
            span,
        )
    };
    match ty {
        Type::Unit => named("Unit", syms),
        Type::Bool => named("Bool", syms),
        Type::Never => named("Never", syms),
        Type::Char => named("Char", syms),
        Type::Int(w) => named(
            match w {
                IntWidth::I8 => "I8",
                IntWidth::I16 => "I16",
                IntWidth::I32 => "I32",
                IntWidth::I64 => "I64",
                IntWidth::U8 => "U8",
                IntWidth::U16 => "U16",
                IntWidth::U32 => "U32",
                IntWidth::U64 => "U64",
                IntWidth::ISize => "ISize",
                IntWidth::USize => "USize",
            },
            syms,
        ),
        Type::Float(FloatWidth::F32) => named("F32", syms),
        Type::Float(FloatWidth::F64) => named("F64", syms),
        Type::BigInt => named("BigInt", syms),
        Type::String => named("String", syms),
        Type::Symbol => named("Symbol", syms),
        Type::Datum => named("Datum", syms),
        Type::Syntax => named("Syntax", syms),
        Type::Any => named("Any", syms),
        Type::Environment => named("Environment", syms),
        Type::Operative => named("Operative", syms),
        Type::TaskScope => named("TaskScope", syms),
        Type::Cell(t) => unary("Cell", t, syms),
        Type::Buffer(t) => unary("Buffer", t, syms),
        Type::Slice(t) => unary("Slice", t, syms),
        Type::ReadSlice(t) => unary("ReadSlice", t, syms),
        Type::FrozenBuffer(t) => unary("FrozenBuffer", t, syms),
        Type::Continuation(t) => unary("Continuation", t, syms),
        Type::Channel(t) => unary("Channel", t, syms),
        Type::Task(t) => unary("Task", t, syms),
        Type::Array { elem, len } => TypeExpr::App(
            Box::new(named("Array", syms)),
            vec![
                type_to_type_expr(elem, type_param, span, syms),
                TypeExpr::Value(TypeConstExpr {
                    kind: TypeConstExprKind::Int(*len as i64),
                    span,
                }),
            ],
            span,
        ),
        Type::Handle(k) => named(
            match k {
                HandleKind::File => "FileHandle",
                HandleKind::TcpListener => "TcpListener",
                HandleKind::TcpStream => "TcpStream",
                HandleKind::Process => "ProcessHandle",
            },
            syms,
        ),
        Type::Fn { params, arity, rest, ret, effects } => TypeExpr::Fn {
            params: params.iter().map(|p| type_to_type_expr(p, type_param, span, syms)).collect(),
            arity: arity.clone(),
            rest: rest.as_ref().map(|r| Box::new(type_to_type_expr(r, type_param, span, syms))),
            ret: Box::new(type_to_type_expr(ret, type_param, span, syms)),
            effects: Some(flisp_ir::EffectRowExpr {
                concrete: effects.concrete,
                vars: effects.vars.iter().map(|v| syms.intern(&format!("__eff${}", v.0))).collect(),
            }),
            span,
        },
        Type::Named { def, args } => {
            if args.is_empty() {
                TypeExpr::Nominal(*def, span)
            } else {
                TypeExpr::App(
                    Box::new(TypeExpr::Nominal(*def, span)),
                    args.iter().map(|a| type_to_type_expr(a, type_param, span, syms)).collect(),
                    span,
                )
            }
        }
        Type::GenericParam(idx) => {
            let sym = if *idx == 0 {
                type_param.unwrap_or_else(|| syms.intern("T"))
            } else {
                syms.intern(&format!("__T{idx}"))
            };
            TypeExpr::Named(sym, span)
        }
        _ => named("Any", syms),
    }
}

impl Expander {
    pub(crate) fn take_interface_bindings(&mut self, module: usize) -> Vec<(SymbolId, BindingEntry)> {
        let mut entries = self.module_exports.remove(&module).unwrap_or_default();
        // Source exports are sorted by name. Importing into one new scope
        // also selects the last same-spelled binding.
        entries.reverse();
        entries.dedup_by_key(|(name, _)| *name);
        entries.reverse();
        entries
    }

    /// Install a checked module as a leaf of the compiler's source graph. Its
    /// nominal table includes any transitive types needed by its exports.
    pub(crate) fn import_interface(
        &mut self, module: usize, interface: CompilationInterface, imported_at: Span, syms: &mut SymbolInterner,
    ) -> Result<Vec<(SymbolId, ImportDeclaration)>, String> {
        let nominal_ids = self.merge_interface_nominals(interface.types, syms)?;
        let first_type_function = self.type_functions.len();
        self.type_functions.extend(interface.type_functions.into_iter().map(|mut def| {
            def.span = imported_at;
            def.body.map_references(&mut |id| nominal_ids[id.0 as usize],
                &mut |id| first_type_function + id, Some(imported_at));
            def
        }));
        let proto_ids = self.merge_interface_protocols(interface.protocols, &nominal_ids, imported_at, syms)?;
        let mut values = Vec::new();
        for mut imp in interface.protocol_impls {
            imp.map_nominals(&mut |id| nominal_ids[id.0 as usize]);
            let proto_id = proto_ids[imp.proto_id.0 as usize];
            let target_expr = type_to_type_expr(&imp.target_type, None, imported_at, syms);
            // Deduplicate transitive concrete protocol impls ONLY when every method has the
            // exact same defining `(owner, symbol)` (diamond re-export). Distinct impls for the
            // same `(proto_id, target_type)` are retained so typechecking reports `E0232`.
            let already_present = !imp.methods.is_empty()
                && self.protocol_impls.iter().any(|existing| {
                    existing.proto_id == proto_id
                        && existing.type_params.is_empty()
                        && existing.protocol_bounds.is_empty()
                        && existing.method_bindings.len() == imp.methods.len()
                        && type_exprs_structurally_eq(&existing.target_type, &target_expr, None, &self.type_functions, 0)
                        && imp.methods.iter().all(|m| {
                            existing
                                .method_bindings
                                .iter()
                                .find(|(ename, _)| *ename == m.method_name)
                                .and_then(|(_, ebid)| self.protocol_impl_origins.get(ebid))
                                == Some(&(m.owner, m.symbol))
                        })
                });
            if already_present {
                continue;
            }
            let mut method_bindings = Vec::with_capacity(imp.methods.len());
            for m in imp.methods {
                let id = self.store.fresh_binding_id();
                self.protocol_impl_origins.insert(id, (m.owner, m.symbol));
                values.push((m.owner, ImportDeclaration { id, name: m.symbol, signature: m.signature }));
                method_bindings.push((m.method_name, id));
            }
            self.protocol_impls.push(ProtocolImpl {
                proto_id,
                type_params: Vec::new(),
                protocol_bounds: Vec::new(),
                target_type: target_expr,
                method_bindings,
                span: imported_at,
            });
        }
        let mut entries = Vec::with_capacity(interface.exports.len());
        for (name, mut binding) in interface.exports {
            binding.rebase_nominals(&nominal_ids);
            let entry = match binding {
                InterfaceBinding::Value { owner, symbol, signature } => {
                    let id = self.store.fresh_binding_id();
                    values.push((owner, ImportDeclaration { id, name: symbol, signature }));
                    BindingEntry::Global(id)
                }
                InterfaceBinding::Type(id) => BindingEntry::Type(id),
                InterfaceBinding::TypeFunction(id) => BindingEntry::TypeFunction(first_type_function + id),
                InterfaceBinding::RecordCtor(id) => BindingEntry::RecordCtor(id),
                InterfaceBinding::FieldGet(id, field) => BindingEntry::FieldGet(id, field),
                InterfaceBinding::FieldSet(id, field) => BindingEntry::FieldSet(id, field),
                InterfaceBinding::VariantCtor { type_id, tag, arity } => BindingEntry::VariantCtor { type_id, tag, arity },
                InterfaceBinding::Protocol(pid) => BindingEntry::Protocol(proto_ids[pid.0 as usize]),
                InterfaceBinding::ProtocolMethod { proto_id, method_idx } => {
                    let pid = proto_ids[proto_id.0 as usize];
                    let methods = &self.protocol_defs[pid.0 as usize].methods;
                    let Some(method) = methods.get(method_idx) else {
                        return Err(format!(
                            "interface protocol method index {method_idx} out of bounds for protocol `{}`",
                            syms.resolve(self.protocol_defs[pid.0 as usize].name)
                        ));
                    };
                    BindingEntry::ProtocolMethod { proto_id: pid, method_idx, binding_id: method.binding_id }
                }
            };
            entries.push((name, entry));
        }
        self.module_exports.insert(module, entries);
        Ok(values)
    }

    fn merge_interface_protocols(
        &mut self,
        incoming: Vec<InterfaceProtocolDef>,
        nominal_ids: &[TypeId],
        imported_at: Span,
        syms: &mut SymbolInterner,
    ) -> Result<Vec<ProtocolId>, String> {
        let mut ids = Vec::with_capacity(incoming.len());
        for mut proto in incoming {
            proto.map_nominals(&mut |id| nominal_ids[id.0 as usize]);
            let mut incoming_methods = Vec::with_capacity(proto.methods.len());
            for (m_name, m_ty) in proto.methods {
                let (params, arity, rest, ret, effects) = match m_ty {
                    Type::Fn { params, arity, rest, ret, effects } => (
                        params
                            .iter()
                            .map(|p| type_to_type_expr(p, Some(proto.type_param), imported_at, syms))
                            .collect::<Vec<TypeExpr>>(),
                        arity,
                        rest.map(|r| type_to_type_expr(&r, Some(proto.type_param), imported_at, syms)),
                        type_to_type_expr(&ret, Some(proto.type_param), imported_at, syms),
                        Some(flisp_ir::EffectRowExpr {
                            concrete: effects.concrete,
                            vars: effects.vars.iter().map(|v| syms.intern(&format!("__eff${}", v.0))).collect(),
                        }),
                    ),
                    _ => {
                        return Err(format!(
                            "non-function method signature for `{}` in protocol `{}`",
                            syms.resolve(m_name),
                            syms.resolve(proto.name)
                        ));
                    }
                };
                incoming_methods.push((m_name, params, arity, rest, ret, effects));
            }
            if let Some(existing) = self.protocol_defs.iter().find(|p| p.identity == proto.identity) {
                let compatible = existing.methods.len() == incoming_methods.len()
                    && existing
                        .methods
                        .iter()
                        .zip(incoming_methods.iter())
                        .all(|(ex, (m_name, params, arity, rest, ret, effects))| {
                            ex.name == *m_name
                                && protocol_method_sig_eq(
                                    ex,
                                    existing.type_param,
                                    params,
                                    arity,
                                    rest,
                                    ret,
                                    effects,
                                    proto.type_param,
                                    &self.type_functions,
                                )
                        });
                if !compatible {
                    return Err(format!(
                        "conflicting checked declarations for protocol `{}`",
                        syms.resolve(proto.name)
                    ));
                }
                ids.push(existing.id);
                continue;
            }
            let pid = ProtocolId(self.protocol_defs.len() as u32);
            let methods = incoming_methods
                .into_iter()
                .map(|(m_name, params, arity, rest, ret, effects)| ProtocolMethodDef {
                    name: m_name,
                    binding_id: self.store.fresh_binding_id(),
                    params,
                    arity,
                    rest,
                    ret,
                    effects,
                    span: imported_at,
                })
                .collect();
            self.protocol_defs.push(ProtocolDef {
                id: pid,
                identity: proto.identity,
                name: proto.name,
                type_param: proto.type_param,
                methods,
                span: imported_at,
            });
            ids.push(pid);
        }
        Ok(ids)
    }

    // Index stable declaration identities first, then translate forward and
    // cyclic edges. This is expected O(V + E), and type tables that disagree
    // are diagnosed before any new layouts are published.
    fn merge_interface_nominals(
        &mut self, mut incoming: Vec<TypeDef>, syms: &SymbolInterner,
    ) -> Result<Vec<TypeId>, String> {
        let known = self.interface_nominals.get_or_insert_with(|| {
            self.type_defs.iter().map(|td| (td.identity, td.id)).collect()
        });
        let mut next = self.type_defs.len() as u32;
        let ids: Vec<_> = incoming.iter().map(|def| {
            known.get(&def.identity).copied().unwrap_or_else(|| {
                let id = TypeId(next);
                next += 1;
                id
            })
        }).collect();
        for def in &mut incoming {
            def.rebase_nominals(&ids);
            if let Some(previous) = self.type_defs.get(def.id.0 as usize) && previous != def {
                return Err(format!("conflicting checked declarations for nominal type `{}`", syms.resolve(def.name)));
            }
        }
        for def in incoming {
            if def.id.0 as usize == self.type_defs.len() {
                known.insert(def.identity, def.id);
                self.type_defs.push(def);
            }
        }
        Ok(ids)
    }

    /// Sources can arrive after an interface that already carried some of
    /// their types. Reuse those IDs while resolving the source fields, then
    /// compare the resulting declarations to the saved interface shapes.
    pub(super) fn merge_source_nominals(
        &mut self, first: usize, scope: ScopeId, fields: &mut [(TypeId, Vec<Syntax>)],
    ) -> Vec<TypeDef> {
        let Some(known) = &mut self.interface_nominals else { return Vec::new(); };
        if self.type_defs[first..].iter().all(|def| !known.contains_key(&def.identity)) {
            known.extend(self.type_defs[first..].iter().map(|def| (def.identity, def.id)));
            return Vec::new();
        }

        let provisional = self.type_defs.split_off(first);
        let mut ids = Vec::with_capacity(provisional.len());
        let mut expected = Vec::new();
        for mut def in provisional {
            if let Some(&id) = known.get(&def.identity) {
                def.id = id;
                ids.push(id);
                expected.push(std::mem::replace(&mut self.type_defs[id.0 as usize], def));
            } else {
                let id = TypeId(self.type_defs.len() as u32);
                def.id = id;
                ids.push(id);
                known.insert(def.identity, id);
                self.type_defs.push(def);
            }
        }
        self.store.rebase_module_nominals(scope, first, &ids);
        self.current_module_opaque_types = self
            .current_module_opaque_types
            .drain()
            .map(|id| if id.0 as usize >= first { ids[id.0 as usize - first] } else { id })
            .collect();
        for (id, _) in fields {
            *id = ids[id.0 as usize - first];
        }
        expected
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConstVal {
    Int(i64),
    Bool(bool),
}

fn eval_const_val(
    expr: &flisp_ir::TypeConstExpr,
    locals: &[(SymbolId, ConstVal)],
    depth: usize,
) -> Option<ConstVal> {
    if depth > 64 {
        return None;
    }
    use flisp_ir::{TypeConstExprKind as K, TypeConstOp as Op};
    match &expr.kind {
        K::Int(n) => Some(ConstVal::Int(*n)),
        K::Bool(b) => Some(ConstVal::Bool(*b)),
        K::Var(s) => locals.iter().rev().find_map(|(n, v)| (*n == *s).then_some(*v)),
        K::If(c, t, e) => match eval_const_val(c, locals, depth + 1)? {
            ConstVal::Bool(cond) => eval_const_val(if cond { t } else { e }, locals, depth + 1),
            ConstVal::Int(_) => None,
        },
        K::Let(binds, body) => {
            // Parallel let: evaluate all RHS expressions in the outer `locals` before binding.
            let mut evaluated = Vec::with_capacity(binds.len());
            for (n, v) in binds {
                evaluated.push((*n, eval_const_val(v, locals, depth + 1)?));
            }
            let mut inner = locals.to_vec();
            inner.extend(evaluated);
            eval_const_val(body, &inner, depth + 1)
        }
        K::Op(Op::Not, args) if args.len() == 1 => match eval_const_val(&args[0], locals, depth + 1)? {
            ConstVal::Bool(b) => Some(ConstVal::Bool(!b)),
            ConstVal::Int(_) => None,
        },
        K::Op(op, args) if args.len() == 2 => {
            let left = eval_const_val(&args[0], locals, depth + 1)?;
            if matches!(op, Op::And | Op::Or) {
                let ConstVal::Bool(lb) = left else { return None };
                if lb == (*op == Op::Or) {
                    return Some(ConstVal::Bool(lb));
                }
                let ConstVal::Bool(rb) = eval_const_val(&args[1], locals, depth + 1)? else {
                    return None;
                };
                return Some(ConstVal::Bool(rb));
            }
            let right = eval_const_val(&args[1], locals, depth + 1)?;
            if matches!(op, Op::Eq | Op::Ne) {
                if std::mem::discriminant(&left) != std::mem::discriminant(&right) {
                    return None;
                }
                return Some(ConstVal::Bool((left == right) == (*op == Op::Eq)));
            }
            let (ConstVal::Int(a), ConstVal::Int(b)) = (left, right) else { return None };
            match op {
                Op::Add => a.checked_add(b).map(ConstVal::Int),
                Op::Sub => a.checked_sub(b).map(ConstVal::Int),
                Op::Mul => a.checked_mul(b).map(ConstVal::Int),
                Op::Div if b != 0 => a.checked_div(b).map(ConstVal::Int),
                Op::Rem if b != 0 => a.checked_rem(b).map(ConstVal::Int),
                Op::Lt => Some(ConstVal::Bool(a < b)),
                Op::Le => Some(ConstVal::Bool(a <= b)),
                Op::Gt => Some(ConstVal::Bool(a > b)),
                Op::Ge => Some(ConstVal::Bool(a >= b)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn type_const_exprs_eq(a: &flisp_ir::TypeConstExpr, b: &flisp_ir::TypeConstExpr) -> bool {
    if let (Some(va), Some(vb)) = (eval_const_val(a, &[], 0), eval_const_val(b, &[], 0)) {
        return va == vb;
    }
    use flisp_ir::TypeConstExprKind::*;
    match (&a.kind, &b.kind) {
        (Int(x), Int(y)) => x == y,
        (Bool(x), Bool(y)) => x == y,
        (Var(x), Var(y)) => x == y,
        (Op(oa, aa), Op(ob, ab)) => {
            oa == ob && aa.len() == ab.len() && aa.iter().zip(ab.iter()).all(|(x, y)| type_const_exprs_eq(x, y))
        }
        (If(ca, ta, ea), If(cb, tb, eb)) => {
            type_const_exprs_eq(ca, cb) && type_const_exprs_eq(ta, tb) && type_const_exprs_eq(ea, eb)
        }
        (Let(ba, xa), Let(bb, xb)) => {
            ba.len() == bb.len()
                && ba.iter().zip(bb.iter()).all(|((na, va), (nb, vb))| na == nb && type_const_exprs_eq(va, vb))
                && type_const_exprs_eq(xa, xb)
        }
        _ => false,
    }
}

fn effect_row_exprs_eq(
    a: &Option<flisp_ir::EffectRowExpr>,
    b: &Option<flisp_ir::EffectRowExpr>,
    eff_map: &mut Vec<(SymbolId, SymbolId)>,
) -> bool {
    let is_top_row = |r: &flisp_ir::EffectRowExpr| {
        r.concrete == flisp_common::EffectSet::TOP && r.vars.is_empty()
    };
    match (a, b) {
        (None, None) => true,
        (Some(ra), Some(rb)) => {
            if ra.concrete != rb.concrete || ra.vars.len() != rb.vars.len() {
                return false;
            }
            for (&va, &vb) in ra.vars.iter().zip(rb.vars.iter()) {
                match eff_map.iter().find(|&&(ea, _)| ea == va) {
                    Some(&(_, mapped_b)) => {
                        if mapped_b != vb {
                            return false;
                        }
                    }
                    None => {
                        if eff_map.iter().any(|&(_, eb)| eb == vb) {
                            return false;
                        }
                        eff_map.push((va, vb));
                    }
                }
            }
            true
        }
        (None, Some(r)) | (Some(r), None) => is_top_row(r),
    }
}

fn subst_const_expr(expr: &flisp_ir::TypeConstExpr, env: &[(SymbolId, &TypeExpr)]) -> flisp_ir::TypeConstExpr {
    use flisp_ir::TypeConstExprKind as K;
    let kind = match &expr.kind {
        K::Int(n) => K::Int(*n),
        K::Bool(b) => K::Bool(*b),
        K::Var(s) => {
            if let Some((_, TypeExpr::Value(v))) = env.iter().find(|(p, _)| p == s) {
                return v.clone();
            }
            K::Var(*s)
        }
        K::Op(op, args) => K::Op(*op, args.iter().map(|a| subst_const_expr(a, env)).collect()),
        K::If(c, t, e) => K::If(
            Box::new(subst_const_expr(c, env)),
            Box::new(subst_const_expr(t, env)),
            Box::new(subst_const_expr(e, env)),
        ),
        K::Let(binds, body) => {
            // Parallel let: substitute all RHS expressions against outer `env`, then shadow for `body`.
            let nb = binds.iter().map(|(n, v)| (*n, subst_const_expr(v, env))).collect();
            let mut inner: Vec<(SymbolId, &TypeExpr)> = env.to_vec();
            for (n, _) in binds {
                inner.retain(|(p, _)| p != n);
            }
            K::Let(nb, Box::new(subst_const_expr(body, &inner)))
        }
    };
    flisp_ir::TypeConstExpr { kind, span: expr.span }
}

fn subst_type_expr(expr: &TypeExpr, env: &[(SymbolId, &TypeExpr)]) -> TypeExpr {
    match expr {
        TypeExpr::Named(s, sp) => env
            .iter()
            .find(|(p, _)| p == s)
            .map(|(_, rep)| (*rep).clone())
            .unwrap_or_else(|| TypeExpr::Named(*s, *sp)),
        TypeExpr::Nominal(id, sp) => TypeExpr::Nominal(*id, *sp),
        TypeExpr::TypeFn(f, sp) => TypeExpr::TypeFn(*f, *sp),
        TypeExpr::Qualified { module, name, span } => TypeExpr::Qualified {
            module: *module,
            name: *name,
            span: *span,
        },
        TypeExpr::App(h, args, sp) => TypeExpr::App(
            Box::new(subst_type_expr(h, env)),
            args.iter().map(|a| subst_type_expr(a, env)).collect(),
            *sp,
        ),
        TypeExpr::Value(c) => TypeExpr::Value(subst_const_expr(c, env)),
        TypeExpr::If { condition, then_ty, else_ty, span } => TypeExpr::If {
            condition: subst_const_expr(condition, env),
            then_ty: Box::new(subst_type_expr(then_ty, env)),
            else_ty: Box::new(subst_type_expr(else_ty, env)),
            span: *span,
        },
        TypeExpr::Let { bindings, body, span } => {
            // Parallel let: substitute all RHS expressions against outer `env`, then shadow for `body`.
            let nb = bindings.iter().map(|(n, v)| (*n, subst_const_expr(v, env))).collect();
            let mut inner: Vec<(SymbolId, &TypeExpr)> = env.to_vec();
            for (n, _) in bindings {
                inner.retain(|(p, _)| p != n);
            }
            TypeExpr::Let {
                bindings: nb,
                body: Box::new(subst_type_expr(body, &inner)),
                span: *span,
            }
        }
        TypeExpr::Fn { params, arity, rest, ret, effects, span } => TypeExpr::Fn {
            params: params.iter().map(|p| subst_type_expr(p, env)).collect(),
            arity: arity.clone(),
            rest: rest.as_ref().map(|r| Box::new(subst_type_expr(r, env))),
            ret: Box::new(subst_type_expr(ret, env)),
            effects: effects.clone(),
            span: *span,
        },
    }
}

pub(crate) fn protocol_method_sig_eq(
    existing: &ProtocolMethodDef,
    existing_param: SymbolId,
    params: &[TypeExpr],
    arity: &flisp_ir::FnArity,
    rest: &Option<TypeExpr>,
    ret: &TypeExpr,
    effects: &Option<flisp_ir::EffectRowExpr>,
    incoming_param: SymbolId,
    type_functions: &[flisp_ir::TypeFunctionDef],
) -> bool {
    let pair = Some((existing_param, incoming_param));
    let mut eff_map: Vec<(SymbolId, SymbolId)> = Vec::new();
    existing.params.len() == params.len()
        && existing.arity == *arity
        && existing
            .params
            .iter()
            .zip(params.iter())
            .all(|(x, y)| type_exprs_structurally_eq_inner(x, y, pair, type_functions, &mut eff_map, 0))
        && match (&existing.rest, rest) {
            (None, None) => true,
            (Some(ra), Some(rb)) => {
                type_exprs_structurally_eq_inner(ra, rb, pair, type_functions, &mut eff_map, 0)
            }
            _ => false,
        }
        && type_exprs_structurally_eq_inner(&existing.ret, ret, pair, type_functions, &mut eff_map, 0)
        && effect_row_exprs_eq(&existing.effects, effects, &mut eff_map)
}

pub(crate) fn type_exprs_structurally_eq(
    a: &TypeExpr,
    b: &TypeExpr,
    param_pair: Option<(SymbolId, SymbolId)>,
    type_functions: &[flisp_ir::TypeFunctionDef],
    depth: usize,
) -> bool {
    let mut eff_map: Vec<(SymbolId, SymbolId)> = Vec::new();
    type_exprs_structurally_eq_inner(a, b, param_pair, type_functions, &mut eff_map, depth)
}

fn type_exprs_structurally_eq_inner(
    a: &TypeExpr,
    b: &TypeExpr,
    param_pair: Option<(SymbolId, SymbolId)>,
    type_functions: &[flisp_ir::TypeFunctionDef],
    eff_map: &mut Vec<(SymbolId, SymbolId)>,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    // Expand nullary and parameterized `deftype` aliases so source `(defimpl ...)` matches `.fli` resolved targets.
    if let TypeExpr::TypeFn(fa, _) = a {
        if let Some(tf) = type_functions.get(*fa) {
            if tf.params.is_empty() {
                return type_exprs_structurally_eq_inner(&tf.body, b, param_pair, type_functions, eff_map, depth + 1);
            }
        }
    }
    if let TypeExpr::TypeFn(fb, _) = b {
        if let Some(tf) = type_functions.get(*fb) {
            if tf.params.is_empty() {
                return type_exprs_structurally_eq_inner(a, &tf.body, param_pair, type_functions, eff_map, depth + 1);
            }
        }
    }
    if let TypeExpr::App(ha, args, _) = a {
        if let TypeExpr::TypeFn(fa, _) = ha.as_ref() {
            if let Some(tf) = type_functions.get(*fa) {
                if tf.params.len() == args.len() {
                    let env: Vec<(SymbolId, &TypeExpr)> = tf
                        .params
                        .iter()
                        .zip(args.iter())
                        .map(|(p, arg)| (p.name, arg))
                        .collect();
                    let expanded = subst_type_expr(&tf.body, &env);
                    return type_exprs_structurally_eq_inner(&expanded, b, param_pair, type_functions, eff_map, depth + 1);
                }
            }
        }
    }
    if let TypeExpr::App(hb, args, _) = b {
        if let TypeExpr::TypeFn(fb, _) = hb.as_ref() {
            if let Some(tf) = type_functions.get(*fb) {
                if tf.params.len() == args.len() {
                    let env: Vec<(SymbolId, &TypeExpr)> = tf
                        .params
                        .iter()
                        .zip(args.iter())
                        .map(|(p, arg)| (p.name, arg))
                        .collect();
                    let expanded = subst_type_expr(&tf.body, &env);
                    return type_exprs_structurally_eq_inner(a, &expanded, param_pair, type_functions, eff_map, depth + 1);
                }
            }
        }
    }
    // Reduce compile-time `TypeExpr::If` and `TypeExpr::Let` so computed `deftype`s match `.fli` types.
    if let TypeExpr::If { condition, then_ty, else_ty, .. } = a {
        if let Some(ConstVal::Bool(cond)) = eval_const_val(condition, &[], 0) {
            let branch = if cond { then_ty } else { else_ty };
            return type_exprs_structurally_eq_inner(branch, b, param_pair, type_functions, eff_map, depth + 1);
        }
    }
    if let TypeExpr::If { condition, then_ty, else_ty, .. } = b {
        if let Some(ConstVal::Bool(cond)) = eval_const_val(condition, &[], 0) {
            let branch = if cond { then_ty } else { else_ty };
            return type_exprs_structurally_eq_inner(a, branch, param_pair, type_functions, eff_map, depth + 1);
        }
    }
    if let TypeExpr::Let { bindings, body, .. } = a {
        // Parallel let: all RHS expressions are evaluated in the outer scope before binding for `body`.
        let owned: Vec<(SymbolId, TypeExpr)> = bindings
            .iter()
            .map(|(n, v)| (*n, TypeExpr::Value(v.clone())))
            .collect();
        let refs: Vec<(SymbolId, &TypeExpr)> = owned.iter().map(|(k, e)| (*k, e)).collect();
        let expanded = subst_type_expr(body, &refs);
        return type_exprs_structurally_eq_inner(&expanded, b, param_pair, type_functions, eff_map, depth + 1);
    }
    if let TypeExpr::Let { bindings, body, .. } = b {
        let owned: Vec<(SymbolId, TypeExpr)> = bindings
            .iter()
            .map(|(n, v)| (*n, TypeExpr::Value(v.clone())))
            .collect();
        let refs: Vec<(SymbolId, &TypeExpr)> = owned.iter().map(|(k, e)| (*k, e)).collect();
        let expanded = subst_type_expr(body, &refs);
        return type_exprs_structurally_eq_inner(a, &expanded, param_pair, type_functions, eff_map, depth + 1);
    }
    match (a, b) {
        (TypeExpr::Nominal(ta, _), TypeExpr::Nominal(tb, _)) => ta == tb,
        (TypeExpr::Named(sa, _), TypeExpr::Named(sb, _)) => {
            if let Some((pa, pb)) = param_pair {
                if *sa == pa || *sb == pb {
                    return *sa == pa && *sb == pb;
                }
            }
            sa == sb
        }
        (TypeExpr::Qualified { module: ma, name: na, .. }, TypeExpr::Qualified { module: mb, name: nb, .. }) => {
            ma == mb && na == nb
        }
        (TypeExpr::TypeFn(fa, _), TypeExpr::TypeFn(fb, _)) => fa == fb,
        (TypeExpr::Value(va), TypeExpr::Value(vb)) => type_const_exprs_eq(va, vb),
        (TypeExpr::App(ha, aa, _), TypeExpr::App(hb, ab, _)) => {
            aa.len() == ab.len()
                && type_exprs_structurally_eq_inner(ha, hb, param_pair, type_functions, eff_map, depth + 1)
                && aa
                    .iter()
                    .zip(ab.iter())
                    .all(|(x, y)| type_exprs_structurally_eq_inner(x, y, param_pair, type_functions, eff_map, depth + 1))
        }
        (
            TypeExpr::Fn { params: pa, arity: ara, rest: ra, ret: reta, effects: ea, .. },
            TypeExpr::Fn { params: pb, arity: arb, rest: rb, ret: retb, effects: eb, .. },
        ) => {
            pa.len() == pb.len()
                && ara == arb
                && pa
                    .iter()
                    .zip(pb.iter())
                    .all(|(x, y)| type_exprs_structurally_eq_inner(x, y, param_pair, type_functions, eff_map, depth + 1))
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(x), Some(y)) => type_exprs_structurally_eq_inner(x, y, param_pair, type_functions, eff_map, depth + 1),
                    _ => false,
                }
                && type_exprs_structurally_eq_inner(reta, retb, param_pair, type_functions, eff_map, depth + 1)
                && effect_row_exprs_eq(ea, eb, eff_map)
        }
        (
            TypeExpr::If { condition: ca, then_ty: ta, else_ty: ea, .. },
            TypeExpr::If { condition: cb, then_ty: tb, else_ty: eb, .. },
        ) => {
            type_const_exprs_eq(ca, cb)
                && type_exprs_structurally_eq_inner(ta, tb, param_pair, type_functions, eff_map, depth + 1)
                && type_exprs_structurally_eq_inner(ea, eb, param_pair, type_functions, eff_map, depth + 1)
        }
        _ => false,
    }
}
