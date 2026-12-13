use crate::env::{BindingEntry, BindingStore};
use flisp_common::{
    BigInt, Diagnostic, OriginTable, Span, SymbolId, SymbolInterner, TargetTriple,
};
use flisp_ir::{TypeDef, TypeDefKind, TypeId};
use flisp_syntax::{Datum, FloatSuffix, IntSuffix, ScopeSet, Syntax, SyntaxKind};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct MacroDef {
    pub name: SymbolId,
    pub params: Vec<SymbolId>,
    pub rest_param: Option<SymbolId>,
    pub body: Syntax,
    pub def_site: Span,
    pub def_scopes: ScopeSet,
}

/// Lexically scoped mutable environment frame for true recursive `letrec` and module helper knots.
#[derive(Debug)]
pub struct MacroEnv {
    bindings: HashMap<SymbolId, MacroVal>,
    parent: Option<Rc<RefCell<MacroEnv>>>,
}

impl MacroEnv {
    pub fn new(parent: Option<Rc<RefCell<MacroEnv>>>) -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(Self {
            bindings: HashMap::new(),
            parent,
        }))
    }

    pub fn get(env: &Rc<RefCell<Self>>, name: SymbolId) -> Option<MacroVal> {
        let cur = env.borrow();
        if let Some(v) = cur.bindings.get(&name) {
            return Some(v.clone());
        }
        cur.parent.as_ref().and_then(|p| Self::get(p, name))
    }

    pub fn contains(env: &Rc<RefCell<Self>>, name: SymbolId) -> bool {
        let cur = env.borrow();
        if cur.bindings.contains_key(&name) {
            return true;
        }
        cur.parent.as_ref().is_some_and(|p| Self::contains(p, name))
    }

    pub fn insert(env: &Rc<RefCell<Self>>, name: SymbolId, val: MacroVal) {
        env.borrow_mut().bindings.insert(name, val);
    }
}

#[derive(Clone, Debug)]
pub struct MacroDefaultParam {
    pub name: SymbolId,
    pub default: Option<Syntax>,
    pub supplied: Option<SymbolId>,
    pub key: Option<SymbolId>,
}

/// O(1) hash-indexed compile-time map keyed by `MacroVal` structural equality.
#[derive(Clone, Debug, Default)]
pub struct MacroMap {
    buckets: HashMap<u64, Vec<(MacroVal, MacroVal)>>,
    len: usize,
}

impl MacroMap {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn contains_key(&self, key: &MacroVal) -> bool {
        let h = key.structural_hash();
        self.buckets
            .get(&h)
            .is_some_and(|b| b.iter().any(|(k, _)| k.structural_eq(key)))
    }

    pub fn get(&self, key: &MacroVal) -> Option<MacroVal> {
        let h = key.structural_hash();
        self.buckets
            .get(&h)
            .and_then(|b| b.iter().find(|(k, _)| k.structural_eq(key)))
            .map(|(_, v)| v.clone())
    }

    pub fn insert(&mut self, key: MacroVal, val: MacroVal) {
        let h = key.structural_hash();
        let bucket = self.buckets.entry(h).or_default();
        if let Some((_, slot)) = bucket.iter_mut().find(|(k, _)| k.structural_eq(&key)) {
            *slot = val;
        } else {
            bucket.push((key, val));
            self.len += 1;
        }
    }

    pub fn remove(&mut self, key: &MacroVal) {
        let h = key.structural_hash();
        if let Some(bucket) = self.buckets.get_mut(&h) {
            let before = bucket.len();
            bucket.retain(|(k, _)| !k.structural_eq(key));
            self.len -= before - bucket.len();
            if bucket.is_empty() {
                self.buckets.remove(&h);
            }
        }
    }
}

/// Deterministic compile-time values used when evaluating user `defmacro` bodies.
#[derive(Clone, Debug)]
pub enum MacroVal {
    Unit,
    Bool(bool),
    Char(char),
    Int(i64),
    BigInt(BigInt),
    Float(f64),
    String(String),
    Symbol(SymbolId),
    Syntax(Syntax),
    Datum(Datum),
    List(Vec<MacroVal>),
    Cell(Rc<RefCell<MacroVal>>),
    Vec(Rc<RefCell<Vec<MacroVal>>>),
    Map(Rc<RefCell<MacroMap>>),
    Record {
        type_id: TypeId,
        type_name: SymbolId,
        fields: Rc<RefCell<Vec<(SymbolId, MacroVal)>>>,
    },
    Variant {
        type_id: TypeId,
        ctor: SymbolId,
        fields: Vec<MacroVal>,
    },
    Env(Rc<RefCell<MacroEnv>>),
    Operative {
        syntax_params: Vec<SymbolId>,
        env_param: SymbolId,
        body: Vec<Syntax>,
        env: Rc<RefCell<MacroEnv>>,
    },
    RecordCtor {
        type_id: TypeId,
        type_name: SymbolId,
        field_names: Vec<SymbolId>,
    },
    FieldGet {
        type_id: TypeId,
        field_idx: usize,
    },
    FieldSet {
        type_id: TypeId,
        field_idx: usize,
    },
    VariantCtor {
        type_id: TypeId,
        ctor: SymbolId,
        arity: usize,
    },
    TypePred {
        type_id: TypeId,
    },
    Closure {
        params: Vec<SymbolId>,
        optional: Vec<MacroDefaultParam>,
        rest: Option<SymbolId>,
        keys: Vec<MacroDefaultParam>,
        body: Vec<Syntax>,
        env: Rc<RefCell<MacroEnv>>,
    },
    /// Internal tail-recursion control signal caught by the enclosing `loop`.
    Recur(Vec<MacroVal>),
}

impl MacroVal {
    pub fn to_datum(&self) -> Option<Datum> {
        match self {
            MacroVal::Datum(d) => Some(d.clone()),
            MacroVal::Syntax(s) => Some(s.to_datum()),
            MacroVal::Symbol(id) => Some(Datum::Symbol(*id)),
            MacroVal::Int(i) => Some(Datum::Int(BigInt::from_i64(*i), IntSuffix::None)),
            MacroVal::BigInt(b) => Some(Datum::Int(b.clone(), IntSuffix::BigInt)),
            MacroVal::Float(f) => Some(Datum::Float(*f, FloatSuffix::None)),
            MacroVal::Char(c) => Some(Datum::Char(*c)),
            MacroVal::String(s) => Some(Datum::String(Arc::from(s.as_str()))),
            MacroVal::Bool(b) => Some(Datum::Bool(*b)),
            MacroVal::Unit => Some(Datum::Nil),
            MacroVal::List(xs) => {
                let mut acc = Datum::Nil;
                for x in xs.iter().rev() {
                    acc = Datum::Pair(Arc::new(x.to_datum()?), Arc::new(acc));
                }
                Some(acc)
            }
            MacroVal::Closure { .. }
            | MacroVal::Recur(_)
            | MacroVal::Cell(_)
            | MacroVal::Vec(_)
            | MacroVal::Map(_)
            | MacroVal::Record { .. }
            | MacroVal::Variant { .. }
            | MacroVal::Env(_)
            | MacroVal::Operative { .. }
            | MacroVal::RecordCtor { .. }
            | MacroVal::FieldGet { .. }
            | MacroVal::FieldSet { .. }
            | MacroVal::VariantCtor { .. }
            | MacroVal::TypePred { .. } => None,
        }
    }

    pub fn as_syntax(&self, span: Span, scopes: &ScopeSet) -> Result<Syntax, Diagnostic> {
        match self {
            MacroVal::Syntax(s) => Ok(s.clone()),
            MacroVal::Datum(d) => Ok(Syntax::from_datum_parts(d, span, flisp_common::OriginId::DUMMY, scopes)),
            MacroVal::Unit => Ok(Syntax::new(SyntaxKind::Nil, span, flisp_common::OriginId::DUMMY, scopes.clone())),
            MacroVal::Bool(b) => Ok(Syntax::new(SyntaxKind::Bool(*b), span, flisp_common::OriginId::DUMMY, scopes.clone())),
            MacroVal::Char(c) => Ok(Syntax::new(SyntaxKind::Char(*c), span, flisp_common::OriginId::DUMMY, scopes.clone())),
            MacroVal::Int(i) => Ok(Syntax::new(
                SyntaxKind::Int(BigInt::from_i64(*i), IntSuffix::None),
                span,
                flisp_common::OriginId::DUMMY,
                scopes.clone(),
            )),
            MacroVal::BigInt(b) => Ok(Syntax::new(
                SyntaxKind::Int(b.clone(), IntSuffix::BigInt),
                span,
                flisp_common::OriginId::DUMMY,
                scopes.clone(),
            )),
            MacroVal::Float(f) => Ok(Syntax::new(
                SyntaxKind::Float(*f, FloatSuffix::None),
                span,
                flisp_common::OriginId::DUMMY,
                scopes.clone(),
            )),
            MacroVal::String(s) => Ok(Syntax::new(
                SyntaxKind::String(Arc::from(s.as_str())),
                span,
                flisp_common::OriginId::DUMMY,
                scopes.clone(),
            )),
            MacroVal::Symbol(id) => Ok(Syntax::symbol(*id, span, flisp_common::OriginId::DUMMY, scopes.clone())),
            MacroVal::List(items) => {
                let mut syn_items = Vec::with_capacity(items.len());
                for x in items {
                    syn_items.push(x.as_syntax(span, scopes)?);
                }
                Ok(Syntax::list(syn_items, span, flisp_common::OriginId::DUMMY, scopes.clone()))
            }
            MacroVal::Closure { .. }
            | MacroVal::Operative { .. }
            | MacroVal::RecordCtor { .. }
            | MacroVal::FieldGet { .. }
            | MacroVal::FieldSet { .. }
            | MacroVal::VariantCtor { .. }
            | MacroVal::TypePred { .. }
            | MacroVal::Env(_)
            | MacroVal::Cell(_)
            | MacroVal::Vec(_)
            | MacroVal::Map(_)
            | MacroVal::Record { .. }
            | MacroVal::Variant { .. } => Err(
                Diagnostic::error("macro expansion cannot return a non-syntax compile-time object as syntax")
                    .with_code("E0104")
                    .with_span(span, "non-syntax value returned from macro"),
            ),
            MacroVal::Recur(_) => Err(
                Diagnostic::error("`recur` used outside of `loop` in macro body")
                    .with_code("E0104")
                    .with_span(span, ""),
            ),
        }
    }

    pub fn expect_bool(&self, span: Span) -> Result<bool, Diagnostic> {
        match self {
            MacroVal::Bool(b) => Ok(*b),
            _ => Err(Diagnostic::error("expected `Bool` condition in macro")
                .with_code("E0104")
                .with_span(span, "non-boolean condition")),
        }
    }

    fn as_bigint(&self) -> Option<BigInt> {
        match self {
            MacroVal::Int(i) => Some(BigInt::from_i64(*i)),
            MacroVal::BigInt(b) => Some(b.clone()),
            _ => None,
        }
    }

    fn structural_hash(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let mut visiting = HashSet::new();
        let mut memo = HashMap::new();
        self.hash_into(&mut hasher, &mut visiting, &mut memo);
        hasher.finish()
    }

    /// Hash `MacroVal` structurally in O(|V| + |E|) while preserving `a == b => hash(a) == hash(b)`
    /// across DAGs with different sharing topologies (and terminating cleanly on cycles).
    /// Returns `true` if a cycle back-edge was encountered during traversal.
    fn hash_into<H: Hasher>(
        &self,
        state: &mut H,
        visiting: &mut HashSet<usize>,
        memo: &mut HashMap<usize, u64>,
    ) -> bool {
        match self {
            MacroVal::Unit => {
                0u8.hash(state);
                false
            }
            MacroVal::Bool(b) => {
                1u8.hash(state);
                b.hash(state);
                false
            }
            MacroVal::Char(c) => {
                2u8.hash(state);
                c.hash(state);
                false
            }
            MacroVal::Int(i) => {
                3u8.hash(state);
                BigInt::from_i64(*i).hash(state);
                false
            }
            MacroVal::BigInt(b) => {
                3u8.hash(state);
                b.hash(state);
                false
            }
            MacroVal::Float(f) => {
                4u8.hash(state);
                let bits = if *f == 0.0 { 0.0f64.to_bits() } else { f.to_bits() };
                bits.hash(state);
                false
            }
            MacroVal::String(s) => {
                5u8.hash(state);
                s.hash(state);
                false
            }
            MacroVal::Symbol(s) => {
                6u8.hash(state);
                s.hash(state);
                false
            }
            MacroVal::Datum(d) => {
                7u8.hash(state);
                d.hash(state);
                false
            }
            MacroVal::Syntax(s) => {
                8u8.hash(state);
                s.to_datum().hash(state);
                false
            }
            MacroVal::List(xs) => {
                9u8.hash(state);
                xs.len().hash(state);
                let mut cyc = false;
                for x in xs {
                    cyc |= x.hash_into(state, visiting, memo);
                }
                cyc
            }
            MacroVal::Variant { type_id, ctor, fields } => {
                10u8.hash(state);
                type_id.hash(state);
                ctor.hash(state);
                fields.len().hash(state);
                let mut cyc = false;
                for f in fields {
                    cyc |= f.hash_into(state, visiting, memo);
                }
                cyc
            }
            MacroVal::Record { type_id, fields, .. } => {
                let ptr = Rc::as_ptr(fields) as usize;
                if let Some(&cached) = memo.get(&ptr) {
                    cached.hash(state);
                    return false;
                }
                if !visiting.insert(ptr) {
                    0xC1C1_E5A1_u64.hash(state);
                    return true;
                }
                let mut sub = std::collections::hash_map::DefaultHasher::new();
                11u8.hash(&mut sub);
                type_id.hash(&mut sub);
                let mut cyc = false;
                {
                    let fref = fields.borrow();
                    fref.len().hash(&mut sub);
                    for (name, val) in fref.iter() {
                        name.hash(&mut sub);
                        cyc |= val.hash_into(&mut sub, visiting, memo);
                    }
                }
                visiting.remove(&ptr);
                let h = sub.finish();
                if !cyc {
                    memo.insert(ptr, h);
                }
                h.hash(state);
                cyc
            }
            _ => {
                std::mem::discriminant(self).hash(state);
                false
            }
        }
    }

    fn structural_eq(&self, other: &MacroVal) -> bool {
        let mut seen = HashSet::new();
        self.structural_eq_inner(other, &mut seen)
    }

    fn structural_eq_inner(&self, other: &MacroVal, seen: &mut HashSet<(usize, usize)>) -> bool {
        match (self, other) {
            (MacroVal::Unit, MacroVal::Unit) => true,
            (MacroVal::Bool(a), MacroVal::Bool(b)) => a == b,
            (MacroVal::Char(a), MacroVal::Char(b)) => a == b,
            (MacroVal::Int(a), MacroVal::Int(b)) => a == b,
            (MacroVal::BigInt(a), MacroVal::BigInt(b)) => a == b,
            (MacroVal::Int(a), MacroVal::BigInt(b)) | (MacroVal::BigInt(b), MacroVal::Int(a)) => {
                &BigInt::from_i64(*a) == b
            }
            (MacroVal::Float(a), MacroVal::Float(b)) => a == b,
            (MacroVal::String(a), MacroVal::String(b)) => a == b,
            (MacroVal::Symbol(a), MacroVal::Symbol(b)) => a == b,
            (MacroVal::Datum(a), MacroVal::Datum(b)) => a == b,
            (MacroVal::Syntax(a), MacroVal::Syntax(b)) => a.to_datum() == b.to_datum(),
            (MacroVal::List(a), MacroVal::List(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.structural_eq_inner(y, seen))
            }
            (
                MacroVal::Variant { type_id: ta, ctor: ca, fields: fa },
                MacroVal::Variant { type_id: tb, ctor: cb, fields: fb },
            ) => {
                ta == tb
                    && ca == cb
                    && fa.len() == fb.len()
                    && fa.iter().zip(fb.iter()).all(|(x, y)| x.structural_eq_inner(y, seen))
            }
            (
                MacroVal::Record { type_id: ta, fields: fa, .. },
                MacroVal::Record { type_id: tb, fields: fb, .. },
            ) => {
                if ta != tb {
                    return false;
                }
                if Rc::ptr_eq(fa, fb) {
                    return true;
                }
                let pair = (Rc::as_ptr(fa) as usize, Rc::as_ptr(fb) as usize);
                // Memoize visited pairs (do not remove on unwind) so shared DAGs compare in O(|V| + |E|).
                if !seen.insert(pair) {
                    return true;
                }
                let a = fa.borrow();
                let b = fb.borrow();
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|((na, va), (nb, vb))| na == nb && va.structural_eq_inner(vb, seen))
            }
            _ => false,
        }
    }
}

/// Deterministic compile-time expansion evaluator (Section 1.2):
/// No wall clock, no randomness, no network access; records compile-time file reads for cache keys.
pub struct MacroEvalCtx<'a> {
    pub syms: &'a mut SymbolInterner,
    pub origins: &'a mut OriginTable,
    pub store: &'a BindingStore,
    pub helpers: &'a [(SymbolId, Syntax)],
    pub type_defs: &'a [TypeDef],
    pub base_dir: Option<&'a Path>,
    pub target: TargetTriple,
    pub gensym_counter: &'a mut u32,
    pub read_files: &'a mut Vec<(String, Vec<u8>)>,
    pub step_budget: usize,
    pub eval_depth: usize,
}

const MAX_MACRO_EVAL_DEPTH: usize = 256;

impl<'a> MacroEvalCtx<'a> {
    pub fn eval_macro(
        &mut self,
        mdef: &MacroDef,
        args: &[Syntax],
        call_span: Span,
    ) -> Result<Syntax, Diagnostic> {
        let base_env = MacroEnv::new(None);
        // Seed only lexically visible compile-time record/data constructors, accessors, and predicates
        // in O(|visible bindings in def_scopes|) instead of scanning every TypeDef in the program.
        for (sym, entry) in self.store.visible_type_entries(&mdef.def_scopes) {
            let Ok(Some(resolved)) = self.store.resolve(sym, &mdef.def_scopes, mdef.def_site, self.syms) else {
                continue;
            };
            if resolved != entry {
                continue;
            }
            match entry {
                BindingEntry::Type(tid) => {
                    if let Some(td) = self.type_defs.get(tid.0 as usize) {
                        let tname = self.syms.resolve(td.name).to_owned();
                        let pred_sym = self.syms.intern(&format!("{tname}?"));
                        MacroEnv::insert(&base_env, pred_sym, MacroVal::TypePred { type_id: td.id });
                    }
                }
                BindingEntry::RecordCtor(tid) => {
                    if let Some(td) = self.type_defs.get(tid.0 as usize) {
                        if let TypeDefKind::Record(rec) = td.kind.effective() {
                            let field_names: Vec<SymbolId> = rec.fields.iter().map(|f| f.name).collect();
                            MacroEnv::insert(
                                &base_env,
                                sym,
                                MacroVal::RecordCtor { type_id: td.id, type_name: td.name, field_names },
                            );
                        }
                    }
                }
                BindingEntry::FieldGet(tid, idx) => {
                    MacroEnv::insert(&base_env, sym, MacroVal::FieldGet { type_id: tid, field_idx: idx });
                }
                BindingEntry::FieldSet(tid, idx) => {
                    MacroEnv::insert(&base_env, sym, MacroVal::FieldSet { type_id: tid, field_idx: idx });
                }
                BindingEntry::VariantCtor { type_id, arity, .. } => {
                    if arity == 0 {
                        MacroEnv::insert(
                            &base_env,
                            sym,
                            MacroVal::Variant { type_id, ctor: sym, fields: Vec::new() },
                        );
                    } else {
                        MacroEnv::insert(
                            &base_env,
                            sym,
                            MacroVal::VariantCtor { type_id, ctor: sym, arity },
                        );
                    }
                }
                _ => {}
            }
        }
        // Seed module-level and `import-syntax` helper `defn`s into a shared recursive frame!
        for (hname, hsyn) in self.helpers {
            if let Some(closure) = self.try_build_fn_value(hsyn, &base_env) {
                MacroEnv::insert(&base_env, *hname, closure);
            }
        }
        let env = MacroEnv::new(Some(base_env));
        if let Some(rest_sym) = mdef.rest_param {
            if args.len() < mdef.params.len() {
                return Err(Diagnostic::error(format!(
                    "macro `{}` expected at least {} arguments, got {}",
                    self.syms.resolve(mdef.name),
                    mdef.params.len(),
                    args.len()
                ))
                .with_code("E0102")
                .with_span(call_span, "macro invocation"));
            }
            for (p, a) in mdef.params.iter().zip(args.iter()) {
                MacroEnv::insert(&env, *p, MacroVal::Syntax(a.clone()));
            }
            let rest_list: Vec<MacroVal> = args[mdef.params.len()..]
                .iter()
                .map(|s| MacroVal::Syntax(s.clone()))
                .collect();
            MacroEnv::insert(&env, rest_sym, MacroVal::List(rest_list));
        } else {
            if args.len() != mdef.params.len() {
                return Err(Diagnostic::error(format!(
                    "macro `{}` expected {} arguments, got {}",
                    self.syms.resolve(mdef.name),
                    mdef.params.len(),
                    args.len()
                ))
                .with_code("E0102")
                .with_span(call_span, "macro invocation"));
            }
            for (p, a) in mdef.params.iter().zip(args.iter()) {
                MacroEnv::insert(&env, *p, MacroVal::Syntax(a.clone()));
            }
        }

        let val = self.eval_expr(&mdef.body, &env)?;
        val.as_syntax(mdef.def_site, &mdef.def_scopes)
    }

    fn try_build_fn_value(&mut self, syn: &Syntax, env: &Rc<RefCell<MacroEnv>>) -> Option<MacroVal> {
        let items = syn.as_list()?;
        if items.len() < 3 {
            return None;
        }
        let head = items[0].as_symbol()?;
        if self.syms.resolve(head) != "fn" {
            return None;
        }
        let (params, optional, rest, keys) = self.parse_fn_params(&items[1]).ok()?;
        let body = self.skip_optional_return_type(&items[2..]);
        Some(MacroVal::Closure {
            params,
            optional,
            rest,
            keys,
            body,
            env: Rc::clone(env),
        })
    }

    fn parse_default_param(&mut self, syn: &Syntax, is_key: bool) -> Result<MacroDefaultParam, Diagnostic> {
        if let Some(sym) = syn.as_symbol() {
            let key = is_key.then(|| self.syms.intern(&format!(":{}", self.syms.resolve(sym))));
            return Ok(MacroDefaultParam { name: sym, default: None, supplied: None, key });
        }
        if let Some(pl) = syn.as_list() {
            if pl.len() >= 2 && pl.len() <= 4 {
                let name = pl[0].as_symbol().ok_or_else(|| {
                    Diagnostic::error("default parameter name must be identifier").with_span(pl[0].span(), "")
                })?;
                let key = is_key.then(|| self.syms.intern(&format!(":{}", self.syms.resolve(name))));
                return match pl.len() {
                    2 => Ok(MacroDefaultParam { name, default: Some(pl[1].clone()), supplied: None, key }),
                    3 => {
                        if self.looks_like_macro_type_ann(&pl[1]) {
                            Ok(MacroDefaultParam { name, default: Some(pl[2].clone()), supplied: None, key })
                        } else {
                            let sup = pl[2].as_symbol().ok_or_else(|| {
                                Diagnostic::error("supplied flag must be identifier").with_span(pl[2].span(), "")
                            })?;
                            Ok(MacroDefaultParam { name, default: Some(pl[1].clone()), supplied: Some(sup), key })
                        }
                    }
                    4 => {
                        let sup = pl[3].as_symbol().ok_or_else(|| {
                            Diagnostic::error("supplied flag must be identifier").with_span(pl[3].span(), "")
                        })?;
                        Ok(MacroDefaultParam { name, default: Some(pl[2].clone()), supplied: Some(sup), key })
                    }
                    _ => unreachable!(),
                };
            }
        }
        Err(Diagnostic::error("invalid `&optional`/`&key` parameter in macro `fn`").with_span(syn.span(), ""))
    }

    #[allow(clippy::type_complexity)]
    fn parse_fn_params(
        &mut self,
        syn: &Syntax,
    ) -> Result<(Vec<SymbolId>, Vec<MacroDefaultParam>, Option<SymbolId>, Vec<MacroDefaultParam>), Diagnostic> {
        let mut params = Vec::new();
        let mut optional = Vec::new();
        let mut rest = None;
        let mut keys = Vec::new();
        let extract_name = |p: &Syntax| -> Result<SymbolId, Diagnostic> {
            if let Some(sym) = p.as_symbol() {
                return Ok(sym);
            }
            if let Some(pl) = p.as_list() {
                if let Some(sym) = pl.first().and_then(|s| s.as_symbol()) {
                    return Ok(sym);
                }
            }
            Err(Diagnostic::error("param must be symbol or `(name Type)`").with_span(p.span(), ""))
        };
        match syn.kind() {
            SyntaxKind::Nil => {}
            SyntaxKind::List(ps) => {
                enum Section { Required, Optional, Key }
                let mut section = Section::Required;
                let mut i = 0;
                while i < ps.len() {
                    if let Some(sym) = ps[i].as_symbol() {
                        let s = self.syms.resolve(sym);
                        if s == "&optional" {
                            section = Section::Optional;
                            i += 1;
                            continue;
                        }
                        if s == "&rest" {
                            if let Some(rp) = ps.get(i + 1) {
                                rest = Some(extract_name(rp)?);
                            }
                            i += 2;
                            continue;
                        }
                        if s == "&key" {
                            section = Section::Key;
                            i += 1;
                            continue;
                        }
                    }
                    match section {
                        Section::Required => params.push(extract_name(&ps[i])?),
                        Section::Optional => optional.push(self.parse_default_param(&ps[i], false)?),
                        Section::Key => keys.push(self.parse_default_param(&ps[i], true)?),
                    }
                    i += 1;
                }
            }
            SyntaxKind::DottedList(ps, tail) => {
                for p in ps.iter() {
                    params.push(extract_name(p)?);
                }
                rest = Some(extract_name(tail)?);
            }
            _ => {
                return Err(Diagnostic::error("invalid `fn` parameter list").with_span(syn.span(), ""));
            }
        }
        Ok((params, optional, rest, keys))
    }

    fn skip_optional_return_type(&self, rest: &[Syntax]) -> Vec<Syntax> {
        if rest.len() >= 2 && self.looks_like_macro_type_ann(&rest[0]) {
            if rest.len() >= 4
                && rest[1].as_symbol().is_some_and(|s| self.syms.resolve(s) == "!")
            {
                return rest[3..].to_vec();
            }
            return rest[1..].to_vec();
        }
        rest.to_vec()
    }

    fn looks_like_macro_type_ann(&self, syn: &Syntax) -> bool {
        if let Some(sym) = syn.as_symbol() {
            return matches!(
                self.syms.resolve(sym),
                "Unit" | "Bool" | "Char" | "I8" | "I16" | "I32" | "I64" | "ISize"
                    | "U8" | "U16" | "U32" | "U64" | "USize" | "F32" | "F64"
                    | "BigInt" | "String" | "Symbol" | "Datum" | "Syntax" | "Any" | "Never"
            );
        }
        if let Some(xs) = syn.as_list() {
            if let Some(h) = xs.first().and_then(|s| s.as_symbol()) {
                return matches!(
                    self.syms.resolve(h),
                    "Fn" | "Buffer" | "Slice" | "ReadSlice" | "FrozenBuffer" | "Array"
                        | "Cell" | "Option" | "Result" | "List" | "Vec" | "Channel" | "Task"
                );
            }
        }
        false
    }

    fn eval_value(
        &mut self,
        expr: &Syntax,
        env: &Rc<RefCell<MacroEnv>>,
    ) -> Result<MacroVal, Diagnostic> {
        let val = self.eval_expr(expr, env)?;
        if matches!(val, MacroVal::Recur(_)) {
            return Err(
                Diagnostic::error("`recur` cannot appear in non-tail position in macro body")
                    .with_code("E0104")
                    .with_span(expr.span(), "non-tail `recur`"),
            );
        }
        Ok(val)
    }

    pub fn eval_expr(
        &mut self,
        expr: &Syntax,
        env: &Rc<RefCell<MacroEnv>>,
    ) -> Result<MacroVal, Diagnostic> {
        if self.eval_depth >= MAX_MACRO_EVAL_DEPTH {
            return Err(
                Diagnostic::error("macro expansion exceeded maximum recursion depth")
                    .with_code("E0103")
                    .with_span(expr.span(), "recursion depth limit exceeded here"),
            );
        }
        self.eval_depth += 1;
        let res = self.eval_expr_inner(expr, env);
        self.eval_depth -= 1;
        res
    }

    fn eval_expr_inner(
        &mut self,
        expr: &Syntax,
        env: &Rc<RefCell<MacroEnv>>,
    ) -> Result<MacroVal, Diagnostic> {
        if self.step_budget == 0 {
            return Err(
                Diagnostic::error("macro expansion exceeded step budget (possible infinite recursion)")
                    .with_code("E0103")
                    .with_span(expr.span(), "expansion aborted here"),
            );
        }
        self.step_budget -= 1;

        match expr.kind() {
            SyntaxKind::Nil => Ok(MacroVal::Unit),
            SyntaxKind::Bool(b) => Ok(MacroVal::Bool(*b)),
            SyntaxKind::Int(v, suf) => {
                if *suf == IntSuffix::BigInt {
                    Ok(MacroVal::BigInt(v.clone()))
                } else if let Some(i) = v.to_i64() {
                    Ok(MacroVal::Int(i))
                } else {
                    Ok(MacroVal::BigInt(v.clone()))
                }
            }
            SyntaxKind::String(s) => Ok(MacroVal::String(s.to_string())),
            SyntaxKind::Char(c) => Ok(MacroVal::Char(*c)),
            SyntaxKind::Float(f, _) => Ok(MacroVal::Float(*f)),
            SyntaxKind::Symbol(id) => MacroEnv::get(env, *id).or_else(|| {
                self.syms.resolve(*id).starts_with(':').then_some(MacroVal::Symbol(*id))
            }).ok_or_else(|| {
                Diagnostic::error(format!(
                    "unbound identifier `{}` in macro body",
                    self.syms.resolve(*id)
                ))
                .with_code("E0104")
                .with_span(expr.span(), "")
            }),
            SyntaxKind::QualifiedSymbol { module, name } => {
                let q = format!("{}::{}", self.syms.resolve(*module), self.syms.resolve(*name));
                if let Some(qid) = self.syms.lookup(&q) {
                    if let Some(v) = MacroEnv::get(env, qid) {
                        return Ok(v);
                    }
                }
                Err(Diagnostic::error(format!(
                    "unbound qualified identifier `{q}` in macro body"
                ))
                .with_code("E0104")
                .with_span(expr.span(), ""))
            }
            SyntaxKind::DottedList(_, _) => Ok(MacroVal::Syntax(expr.clone())),
            SyntaxKind::List(items) => {
                if items.is_empty() {
                    return Ok(MacroVal::Unit);
                }
                if let Some(head_sym) = items[0].as_symbol()
                    && !MacroEnv::contains(env, head_sym)
                {
                    let head = self.syms.resolve(head_sym).to_owned();
                    match head.as_str() {
                        "quote" => {
                            if items.len() != 2 {
                                return Err(Diagnostic::error("`quote` expects 1 argument").with_span(expr.span(), ""));
                            }
                            return Ok(MacroVal::Datum(items[1].to_datum()));
                        }
                        "quasiquote" => {
                            if items.len() != 2 {
                                return Err(Diagnostic::error("`quasiquote` expects 1 argument").with_span(expr.span(), ""));
                            }
                            let expanded = self.expand_quasiquote(&items[1], 0, env)?;
                            return Ok(MacroVal::Datum(expanded));
                        }
                        "syntax" => {
                            if items.len() != 2 {
                                return Err(Diagnostic::error("`syntax` expects 1 argument").with_span(expr.span(), ""));
                            }
                            return Ok(MacroVal::Syntax(items[1].clone()));
                        }
                        "quasisyntax" => {
                            if items.len() != 2 {
                                return Err(Diagnostic::error("`quasisyntax` expects 1 argument").with_span(expr.span(), ""));
                            }
                            let expanded = self.expand_quasisyntax(&items[1], 0, env)?;
                            return Ok(MacroVal::Syntax(expanded));
                        }
                        "the" => {
                            if items.len() != 3 {
                                return Err(Diagnostic::error("`the` expects `(the Type expr)`").with_span(expr.span(), ""));
                            }
                            return self.eval_expr(&items[2], env);
                        }
                        "and" => {
                            let mut last = MacroVal::Bool(true);
                            for (i, sub) in items[1..].iter().enumerate() {
                                let is_last = i + 1 == items.len() - 1;
                                last = if is_last {
                                    self.eval_expr(sub, env)?
                                } else {
                                    self.eval_value(sub, env)?
                                };
                                if matches!(last, MacroVal::Recur(_)) {
                                    return Ok(last);
                                }
                                if !last.expect_bool(sub.span())? {
                                    return Ok(MacroVal::Bool(false));
                                }
                            }
                            return Ok(last);
                        }
                        "or" => {
                            for (i, sub) in items[1..].iter().enumerate() {
                                let is_last = i + 1 == items.len() - 1;
                                let v = if is_last {
                                    self.eval_expr(sub, env)?
                                } else {
                                    self.eval_value(sub, env)?
                                };
                                if matches!(v, MacroVal::Recur(_)) {
                                    return Ok(v);
                                }
                                if v.expect_bool(sub.span())? {
                                    return Ok(MacroVal::Bool(true));
                                }
                            }
                            return Ok(MacroVal::Bool(false));
                        }
                        "when" => {
                            if items.len() < 3 {
                                return Err(Diagnostic::error("`when` expects condition and body").with_span(expr.span(), ""));
                            }
                            if self.eval_value(&items[1], env)?.expect_bool(items[1].span())? {
                                return self.eval_body(&items[2..], env);
                            }
                            return Ok(MacroVal::Unit);
                        }
                        "unless" => {
                            if items.len() < 3 {
                                return Err(Diagnostic::error("`unless` expects condition and body").with_span(expr.span(), ""));
                            }
                            if !self.eval_value(&items[1], env)?.expect_bool(items[1].span())? {
                                return self.eval_body(&items[2..], env);
                            }
                            return Ok(MacroVal::Unit);
                        }
                        "letrec" => {
                            if items.len() < 3 {
                                return Err(Diagnostic::error("`letrec` expects bindings and body").with_span(expr.span(), ""));
                            }
                            let bindings = items[1].as_list().ok_or_else(|| {
                                Diagnostic::error("`letrec` bindings must be a list").with_span(items[1].span(), "")
                            })?;
                            // Shared mutable environment frame: closures captured inside `next_env`
                            // automatically see ALL sibling bindings at arbitrary recursion depth!
                            let next_env = MacroEnv::new(Some(Rc::clone(env)));
                            for b in bindings {
                                let pair = b.as_list().ok_or_else(|| {
                                    Diagnostic::error("`letrec` binding must be `(name expr)`").with_span(b.span(), "")
                                })?;
                                if pair.len() != 2 {
                                    return Err(Diagnostic::error("`letrec` binding must have 2 elements").with_span(b.span(), ""));
                                }
                                let bname = pair[0].as_symbol().ok_or_else(|| {
                                    Diagnostic::error("`letrec` binding name must be identifier").with_span(pair[0].span(), "")
                                })?;
                                let v = self.eval_value(&pair[1], &next_env)?;
                                MacroEnv::insert(&next_env, bname, v);
                            }
                            return self.eval_body(&items[2..], &next_env);
                        }
                        "recur" => {
                            let mut next_vals = Vec::with_capacity(items.len() - 1);
                            for a in &items[1..] {
                                next_vals.push(self.eval_value(a, env)?);
                            }
                            return Ok(MacroVal::Recur(next_vals));
                        }
                        "loop" => {
                            if items.len() < 3 {
                                return Err(Diagnostic::error("`loop` expects bindings and body").with_span(expr.span(), ""));
                            }
                            let bindings = items[1].as_list().ok_or_else(|| {
                                Diagnostic::error("`loop` bindings must be a list").with_span(items[1].span(), "")
                            })?;
                            let mut params = Vec::with_capacity(bindings.len());
                            let mut cur_vals = Vec::with_capacity(bindings.len());
                            for b in bindings {
                                let pair = b.as_list().ok_or_else(|| {
                                    Diagnostic::error("`loop` binding must be `(name init)`").with_span(b.span(), "")
                                })?;
                                if pair.len() < 2 || pair.len() > 3 {
                                    return Err(Diagnostic::error("`loop` binding must be `(name [Type] init)`").with_span(b.span(), ""));
                                }
                                let bname = pair[0].as_symbol().ok_or_else(|| {
                                    Diagnostic::error("`loop` binding name must be identifier").with_span(pair[0].span(), "")
                                })?;
                                let init_expr = if pair.len() == 3 { &pair[2] } else { &pair[1] };
                                params.push(bname);
                                cur_vals.push(self.eval_value(init_expr, env)?);
                            }
                            let loop_body = &items[2..];
                            loop {
                                let iter_env = MacroEnv::new(Some(Rc::clone(env)));
                                for (p, v) in params.iter().zip(cur_vals.iter()) {
                                    MacroEnv::insert(&iter_env, *p, v.clone());
                                }
                                match self.eval_body(loop_body, &iter_env)? {
                                    MacroVal::Recur(next_vals) => {
                                        if next_vals.len() != params.len() {
                                            return Err(
                                                Diagnostic::error("`recur` arity mismatch in macro `loop`")
                                                    .with_span(expr.span(), ""),
                                            );
                                        }
                                        cur_vals = next_vals;
                                    }
                                    other => return Ok(other),
                                }
                            }
                        }
                        "if" => {
                            if items.len() != 4 {
                                return Err(Diagnostic::error("`if` expects 3 arguments").with_span(expr.span(), ""));
                            }
                            let c = self.eval_value(&items[1], env)?;
                            return if c.expect_bool(items[1].span())? {
                                self.eval_expr(&items[2], env)
                            } else {
                                self.eval_expr(&items[3], env)
                            };
                        }
                        "begin" => {
                            return self.eval_body(&items[1..], env);
                        }
                        "let" | "let*" => {
                            if items.len() < 3 {
                                return Err(Diagnostic::error("`let` expects bindings and body").with_span(expr.span(), ""));
                            }
                            let bindings = items[1].as_list().ok_or_else(|| {
                                Diagnostic::error("`let` bindings must be a list").with_span(items[1].span(), "")
                            })?;
                            let next_env = MacroEnv::new(Some(Rc::clone(env)));
                            let is_star = head == "let*";
                            for b in bindings {
                                let pair = b.as_list().ok_or_else(|| {
                                    Diagnostic::error("`let` binding must be `(name [Type] expr)`").with_span(b.span(), "")
                                })?;
                                if pair.len() < 2 || pair.len() > 3 {
                                    return Err(Diagnostic::error("`let` binding must have 2 or 3 elements").with_span(b.span(), ""));
                                }
                                let bname = pair[0].as_symbol().ok_or_else(|| {
                                    Diagnostic::error("`let` binding name must be identifier").with_span(pair[0].span(), "")
                                })?;
                                let init_expr = if pair.len() == 3 { &pair[2] } else { &pair[1] };
                                let v = if is_star {
                                    self.eval_value(init_expr, &next_env)?
                                } else {
                                    self.eval_value(init_expr, env)?
                                };
                                MacroEnv::insert(&next_env, bname, v);
                            }
                            return self.eval_body(&items[2..], &next_env);
                        }
                        "fn" => {
                            if items.len() < 3 {
                                return Err(Diagnostic::error("`fn` expects params and body").with_span(expr.span(), ""));
                            }
                            let (params, optional, rest, keys) = self.parse_fn_params(&items[1])?;
                            let body = self.skip_optional_return_type(&items[2..]);
                            return Ok(MacroVal::Closure {
                                params,
                                optional,
                                rest,
                                keys,
                                body,
                                env: Rc::clone(env),
                            });
                        }
                        "vau" => {
                            if items.len() < 4 {
                                return Err(Diagnostic::error("`vau` expects `(vau (params...) env-param [RetTy] body...)`").with_span(expr.span(), ""));
                            }
                            let formals = items[1].as_list().ok_or_else(|| {
                                Diagnostic::error("`vau` expects a parameter list").with_span(items[1].span(), "")
                            })?;
                            let mut seen_params = HashSet::with_capacity(formals.len() + 1);
                            let mut syntax_params = Vec::with_capacity(formals.len());
                            for f in formals {
                                let s = f.as_symbol().ok_or_else(|| {
                                    Diagnostic::error("`vau` parameter must be identifier").with_span(f.span(), "")
                                })?;
                                if !seen_params.insert(s) {
                                    return Err(Diagnostic::error(format!(
                                        "duplicate `vau` parameter `{}`",
                                        self.syms.resolve(s)
                                    ))
                                    .with_span(f.span(), ""));
                                }
                                syntax_params.push(s);
                            }
                            let env_param = items[2].as_symbol().ok_or_else(|| {
                                Diagnostic::error("`vau` environment parameter must be identifier").with_span(items[2].span(), "")
                            })?;
                            if !seen_params.insert(env_param) {
                                return Err(Diagnostic::error(format!(
                                    "duplicate `vau` parameter `{}`",
                                    self.syms.resolve(env_param)
                                ))
                                .with_span(items[2].span(), ""));
                            }
                            let body = self.skip_optional_return_type(&items[3..]);
                            return Ok(MacroVal::Operative {
                                syntax_params,
                                env_param,
                                body,
                                env: Rc::clone(env),
                            });
                        }
                        "current-env" => {
                            return Ok(MacroVal::Env(Rc::clone(env)));
                        }
                        "capture-environment" => {
                            let captured = MacroEnv::new(None);
                            for item in &items[1..] {
                                let Some(s) = item.as_symbol() else {
                                    return Err(Diagnostic::error("`capture-environment` expects identifiers")
                                        .with_span(item.span(), ""));
                                };
                                let Some(v) = MacroEnv::get(env, s) else {
                                    return Err(Diagnostic::error(format!(
                                        "cannot capture unbound identifier `{}` in macro body",
                                        self.syms.resolve(s)
                                    ))
                                    .with_span(item.span(), ""));
                                };
                                MacroEnv::insert(&captured, s, v);
                            }
                            return Ok(MacroVal::Env(captured));
                        }
                        "operate" => {
                            if items.len() < 3 {
                                return Err(Diagnostic::error("`operate` expects `(operate operative env operand...)`").with_span(expr.span(), ""));
                            }
                            let op = self.eval_value(&items[1], env)?;
                            let dyn_env = match self.eval_value(&items[2], env)? {
                                MacroVal::Env(e) => e,
                                _ => return Err(Diagnostic::error("`operate` second argument must be an environment").with_span(items[2].span(), "")),
                            };
                            let operands = &items[3..];
                            match op {
                                MacroVal::Operative { syntax_params, env_param, body, env: lex_env } => {
                                    if operands.len() != syntax_params.len() {
                                        return Err(Diagnostic::error("`operate` operand count mismatch").with_span(expr.span(), ""));
                                    }
                                    let call_env = MacroEnv::new(Some(lex_env));
                                    for (p, operand) in syntax_params.iter().zip(operands.iter()) {
                                        MacroEnv::insert(&call_env, *p, MacroVal::Syntax(operand.clone()));
                                    }
                                    MacroEnv::insert(&call_env, env_param, MacroVal::Env(dyn_env));
                                    return self.eval_body(&body, &call_env);
                                }
                                _ => return Err(Diagnostic::error("`operate` first argument must be an operative").with_span(items[1].span(), "")),
                            }
                        }
                        "eval" => {
                            if items.len() != 3 {
                                return Err(Diagnostic::error("`eval` expects `(eval syntax env)`").with_span(expr.span(), ""));
                            }
                            let syn_val = self.eval_value(&items[1], env)?;
                            let target_env = match self.eval_value(&items[2], env)? {
                                MacroVal::Env(e) => e,
                                _ => return Err(Diagnostic::error("`eval` second argument must be an environment").with_span(items[2].span(), "")),
                            };
                            let syn = syn_val.as_syntax(items[1].span(), items[1].scopes())?;
                            return self.eval_value(&syn, &target_env);
                        }
                        "cond" => {
                            for clause in &items[1..] {
                                let cl = clause.as_list().ok_or_else(|| {
                                    Diagnostic::error("`cond` clause must be a list").with_span(clause.span(), "")
                                })?;
                                if cl.len() < 2 {
                                    return Err(Diagnostic::error("`cond` clause too short").with_span(clause.span(), ""));
                                }
                                let is_else = cl[0]
                                    .as_symbol()
                                    .map(|s| self.syms.resolve(s) == "else")
                                    .unwrap_or(false);
                                if is_else || self.eval_value(&cl[0], env)?.expect_bool(cl[0].span())? {
                                    return self.eval_body(&cl[1..], env);
                                }
                            }
                            return Ok(MacroVal::Unit);
                        }
                        "match" => {
                            if items.len() < 3 {
                                return Err(Diagnostic::error("`match` expects scrutinee and arms").with_span(expr.span(), ""));
                            }
                            let scrut = self.eval_value(&items[1], env)?;
                            for arm in &items[2..] {
                                let parts = arm.as_list().ok_or_else(|| {
                                    Diagnostic::error("`match` arm must be a list").with_span(arm.span(), "")
                                })?;
                                if parts.len() < 2 {
                                    return Err(Diagnostic::error("`match` arm too short").with_span(arm.span(), ""));
                                }
                                let arm_env = MacroEnv::new(Some(Rc::clone(env)));
                                if self.match_pattern(&parts[0], &scrut, &arm_env) {
                                    let body_start = if parts.len() >= 4
                                        && parts[1].as_symbol().is_some_and(|s| self.syms.resolve(s) == ":when")
                                    {
                                        if !self.eval_value(&parts[2], &arm_env)?.expect_bool(parts[2].span())? {
                                            continue;
                                        }
                                        3
                                    } else {
                                        1
                                    };
                                    return self.eval_body(&parts[body_start..], &arm_env);
                                }
                            }
                            return Err(Diagnostic::error("non-exhaustive `match` in macro body").with_span(expr.span(), ""));
                        }
                        _ => {
                            if let Some(res) = self.try_eval_builtin(&head, &items[1..], env, expr.span())? {
                                return Ok(res);
                            }
                        }
                    }
                }
                // User closure / data constructor application
                let callee = self.eval_value(&items[0], env)?;
                if matches!(callee, MacroVal::Operative { .. }) {
                    return Err(Diagnostic::error(
                        "operatives cannot be called directly in macro body; use `(operate op env ...)`",
                    )
                    .with_code("E0104")
                    .with_span(expr.span(), ""));
                }
                let mut args = Vec::with_capacity(items.len() - 1);
                for a in &items[1..] {
                    args.push(self.eval_value(a, env)?);
                }
                self.apply_closure(callee, args, expr.span())
            }
        }
    }

    fn eval_body(
        &mut self,
        forms: &[Syntax],
        env: &Rc<RefCell<MacroEnv>>,
    ) -> Result<MacroVal, Diagnostic> {
        let mut last = MacroVal::Unit;
        for (idx, sub) in forms.iter().enumerate() {
            let is_last = idx + 1 == forms.len();
            last = if is_last {
                self.eval_expr(sub, env)?
            } else {
                self.eval_value(sub, env)?
            };
        }
        Ok(last)
    }

    fn match_pattern(&self, pat: &Syntax, val: &MacroVal, env: &Rc<RefCell<MacroEnv>>) -> bool {
        match pat.kind() {
            SyntaxKind::Symbol(id) => {
                let name = self.syms.resolve(*id);
                if name == "_" {
                    return true;
                }
                if let Some(MacroVal::Variant { type_id: p_tid, ctor: p_ctor, fields: p_fields }) =
                    MacroEnv::get(env, *id)
                {
                    if p_fields.is_empty() {
                        return matches!(
                            val,
                            MacroVal::Variant { type_id, ctor, fields }
                            if *type_id == p_tid && *ctor == p_ctor && fields.is_empty()
                        );
                    }
                }
                MacroEnv::insert(env, *id, val.clone());
                true
            }
            SyntaxKind::Bool(b) => matches!(val, MacroVal::Bool(v) if v == b),
            SyntaxKind::Char(c) => matches!(val, MacroVal::Char(v) if v == c),
            SyntaxKind::String(s) => matches!(val, MacroVal::String(v) if v.as_str() == s.as_ref()),
            SyntaxKind::Int(i, _) => val.as_bigint().is_some_and(|b| &b == i),
            SyntaxKind::Nil => matches!(val, MacroVal::Unit)
                || matches!(val, MacroVal::List(xs) if xs.is_empty())
                || matches!(val, MacroVal::Syntax(s) if s.is_nil())
                || matches!(val, MacroVal::Datum(Datum::Nil)),
            SyntaxKind::List(pats) => {
                if pats.len() == 2 && pats[0].as_symbol().is_some_and(|s| self.syms.resolve(s) == "quote") {
                    let target = MacroVal::Datum(pats[1].to_datum());
                    return val.structural_eq(&target);
                }
                if let Some(head_sym) = pats.first().and_then(|s| s.as_symbol()) {
                    if let MacroVal::Variant { type_id, ctor, fields } = val {
                        if let Some(MacroVal::VariantCtor { type_id: p_tid, ctor: p_ctor, arity }) =
                            MacroEnv::get(env, head_sym)
                        {
                            if *type_id == p_tid && *ctor == p_ctor && pats.len() - 1 == arity && fields.len() == arity {
                                return pats[1..].iter().zip(fields.iter()).all(|(p, v)| self.match_pattern(p, v, env));
                            }
                            return false;
                        }
                        if *ctor == head_sym && pats.len() - 1 == fields.len() {
                            // Enforce `opaque` encapsulation: outside the defining module (where the variant
                            // constructor is not lexically visible in `env`), an opaque sum cannot be destructured.
                            if self
                                .type_defs
                                .get(type_id.0 as usize)
                                .is_some_and(|td| matches!(td.kind, TypeDefKind::Opaque { .. }))
                            {
                                return false;
                            }
                            return pats[1..].iter().zip(fields.iter()).all(|(p, v)| self.match_pattern(p, v, env));
                        }
                        return false;
                    }
                    if let MacroVal::Record { type_id, type_name, fields } = val {
                        if *type_name == head_sym {
                            let is_opaque = self
                                .type_defs
                                .get(type_id.0 as usize)
                                .is_some_and(|td| matches!(td.kind, TypeDefKind::Opaque { .. }));
                            if is_opaque && pats.len() == 1 {
                                let ctor_name = format!("make-{}", self.syms.resolve(*type_name));
                                let has_ctor = self
                                    .syms
                                    .lookup(&ctor_name)
                                    .and_then(|csym| MacroEnv::get(env, csym))
                                    .is_some_and(|v| matches!(v, MacroVal::RecordCtor { type_id: tid, .. } if tid == *type_id));
                                if !has_ctor {
                                    return false;
                                }
                            }
                            let fref = fields.borrow();
                            for spec in &pats[1..] {
                                let Some(pair) = spec.as_list() else { return false };
                                if pair.len() != 2 {
                                    return false;
                                }
                                let Some(fname) = pair[0].as_symbol() else { return false };
                                let Some((fidx, (_, fval))) = fref.iter().enumerate().find(|(_, (n, _))| *n == fname) else {
                                    return false;
                                };
                                if is_opaque {
                                    // Enforce opaque record field encapsulation: each matched field must have
                                    // its exact field getter (`<Type>-<field>` matching both `type_id` and `field_idx`)
                                    // visible in `env`.
                                    let getter_name = format!(
                                        "{}-{}",
                                        self.syms.resolve(*type_name),
                                        self.syms.resolve(fname)
                                    );
                                    let has_getter = self
                                        .syms
                                        .lookup(&getter_name)
                                        .and_then(|gsym| MacroEnv::get(env, gsym))
                                        .is_some_and(|v| {
                                            matches!(
                                                v,
                                                MacroVal::FieldGet { type_id: tid, field_idx: gidx }
                                                    if tid == *type_id && gidx == fidx
                                            )
                                        });
                                    if !has_getter {
                                        return false;
                                    }
                                }
                                if !self.match_pattern(&pair[1], fval, env) {
                                    return false;
                                }
                            }
                            return true;
                        }
                        return false;
                    }
                }
                let elems: Vec<MacroVal> = match val {
                    MacroVal::List(xs) => xs.clone(),
                    MacroVal::Syntax(s) => match s.as_list() {
                        Some(xs) => xs.iter().cloned().map(MacroVal::Syntax).collect(),
                        None => return false,
                    },
                    _ => return false,
                };
                if elems.len() != pats.len() {
                    return false;
                }
                pats.iter().zip(elems.iter()).all(|(p, e)| self.match_pattern(p, e, env))
            }
            _ => false,
        }
    }

    fn apply_closure(
        &mut self,
        callee: MacroVal,
        args: Vec<MacroVal>,
        span: Span,
    ) -> Result<MacroVal, Diagnostic> {
        match callee {
            MacroVal::RecordCtor { type_id, type_name, field_names } => {
                if args.len() != field_names.len() {
                    return Err(Diagnostic::error("record constructor arity mismatch in macro body").with_span(span, ""));
                }
                let fields = field_names.into_iter().zip(args).collect();
                Ok(MacroVal::Record {
                    type_id,
                    type_name,
                    fields: Rc::new(RefCell::new(fields)),
                })
            }
            MacroVal::FieldGet { type_id, field_idx } => match args.as_slice() {
                [MacroVal::Record { type_id: tid, fields, .. }] if *tid == type_id => {
                    Ok(fields.borrow()[field_idx].1.clone())
                }
                _ => Err(Diagnostic::error("record accessor type/arity mismatch in macro body").with_span(span, "")),
            },
            MacroVal::FieldSet { type_id, field_idx } => match args.as_slice() {
                [MacroVal::Record { type_id: tid, fields, .. }, val] if *tid == type_id => {
                    fields.borrow_mut()[field_idx].1 = val.clone();
                    Ok(MacroVal::Unit)
                }
                _ => Err(Diagnostic::error("record mutator type/arity mismatch in macro body").with_span(span, "")),
            },
            MacroVal::VariantCtor { type_id, ctor, arity } => {
                if args.len() != arity {
                    return Err(Diagnostic::error("variant constructor arity mismatch in macro body").with_span(span, ""));
                }
                Ok(MacroVal::Variant { type_id, ctor, fields: args })
            }
            MacroVal::TypePred { type_id } => {
                if args.len() != 1 {
                    return Err(Diagnostic::error("type predicate expects 1 argument").with_span(span, ""));
                }
                let ok = match &args[0] {
                    MacroVal::Record { type_id: tid, .. } | MacroVal::Variant { type_id: tid, .. } => *tid == type_id,
                    _ => false,
                };
                Ok(MacroVal::Bool(ok))
            }
            MacroVal::Closure {
                params,
                optional,
                rest,
                keys,
                body,
                env,
            } => {
                let call_env = MacroEnv::new(Some(env));
                // Split trailing keyword pairs if `keys` is non-empty!
                let mut positional_args = Vec::new();
                let mut kw_map: HashMap<SymbolId, MacroVal> = HashMap::new();
                if !keys.is_empty() {
                    let mut i = 0;
                    while i < args.len() {
                        if i >= params.len()
                            && let MacroVal::Symbol(ksym) = &args[i]
                            && self.syms.resolve(*ksym).starts_with(':')
                        {
                            if !keys.iter().any(|k| k.key == Some(*ksym)) {
                                return Err(Diagnostic::error(format!(
                                    "unknown keyword argument `{}` in macro call",
                                    self.syms.resolve(*ksym)
                                ))
                                .with_span(span, ""));
                            }
                            if i + 1 >= args.len() {
                                return Err(Diagnostic::error("missing value for keyword argument in macro call").with_span(span, ""));
                            }
                            if kw_map.contains_key(ksym) {
                                return Err(Diagnostic::error("duplicate keyword argument in macro call").with_span(span, ""));
                            }
                            kw_map.insert(*ksym, args[i + 1].clone());
                            i += 2;
                            continue;
                        }
                        positional_args.push(args[i].clone());
                        i += 1;
                    }
                } else {
                    positional_args = args;
                }
                let max_pos = params.len() + optional.len();
                if positional_args.len() < params.len() || (rest.is_none() && positional_args.len() > max_pos) {
                    return Err(Diagnostic::error("wrong arity in macro helper call").with_span(span, ""));
                }
                for (p, a) in params.iter().zip(positional_args.iter()) {
                    MacroEnv::insert(&call_env, *p, a.clone());
                }
                for (idx, opt) in optional.iter().enumerate() {
                    let pos_idx = params.len() + idx;
                    if pos_idx < positional_args.len() {
                        MacroEnv::insert(&call_env, opt.name, positional_args[pos_idx].clone());
                        if let Some(sup) = opt.supplied {
                            MacroEnv::insert(&call_env, sup, MacroVal::Bool(true));
                        }
                    } else {
                        let v = if let Some(ref def) = opt.default {
                            self.eval_value(def, &call_env)?
                        } else {
                            MacroVal::Unit
                        };
                        MacroEnv::insert(&call_env, opt.name, v);
                        if let Some(sup) = opt.supplied {
                            MacroEnv::insert(&call_env, sup, MacroVal::Bool(false));
                        }
                    }
                }
                if let Some(rsym) = rest {
                    let tail = if positional_args.len() > max_pos {
                        positional_args[max_pos..].to_vec()
                    } else {
                        Vec::new()
                    };
                    MacroEnv::insert(&call_env, rsym, MacroVal::List(tail));
                }
                for kp in &keys {
                    let ksym = kp.key.expect("keyword param has key");
                    if let Some(val) = kw_map.remove(&ksym) {
                        MacroEnv::insert(&call_env, kp.name, val);
                        if let Some(sup) = kp.supplied {
                            MacroEnv::insert(&call_env, sup, MacroVal::Bool(true));
                        }
                    } else {
                        let v = if let Some(ref def) = kp.default {
                            self.eval_value(def, &call_env)?
                        } else {
                            MacroVal::Unit
                        };
                        MacroEnv::insert(&call_env, kp.name, v);
                        if let Some(sup) = kp.supplied {
                            MacroEnv::insert(&call_env, sup, MacroVal::Bool(false));
                        }
                    }
                }
                let res = self.eval_body(&body, &call_env)?;
                if matches!(res, MacroVal::Recur(_)) {
                    return Err(Diagnostic::error("`recur` cannot escape a macro function body").with_code("E0104").with_span(span, ""));
                }
                Ok(res)
            }
            _ => Err(Diagnostic::error("attempted to call non-function in macro body").with_span(span, "")),
        }
    }

    fn resolve_ident_for_free_eq(
        &self,
        syn: &Syntax,
    ) -> Option<(Option<(SymbolId, Option<SymbolId>)>, Option<crate::env::BindingEntry>)> {
        match syn.kind() {
            SyntaxKind::Symbol(sym) => {
                if let Some(res) = syn.resolved() {
                    return Some((Some((*sym, None)), Some(crate::env::BindingEntry::Local(flisp_ir::BindingId(res)))));
                }
                let entry = self.store.resolve(*sym, syn.scopes(), syn.span(), self.syms).ok().flatten();
                Some((Some((*sym, None)), entry))
            }
            SyntaxKind::QualifiedSymbol { module, name } => {
                if let Some(res) = syn.resolved() {
                    return Some((
                        Some((*module, Some(*name))),
                        Some(crate::env::BindingEntry::Local(flisp_ir::BindingId(res))),
                    ));
                }
                let q = format!("{}::{}", self.syms.resolve(*module), self.syms.resolve(*name));
                let entry = self
                    .syms
                    .lookup(&q)
                    .and_then(|qsym| self.store.resolve(qsym, syn.scopes(), syn.span(), self.syms).ok().flatten());
                Some((Some((*module, Some(*name))), entry))
            }
            _ => None,
        }
    }

    fn try_eval_builtin(
        &mut self,
        name: &str,
        arg_exprs: &[Syntax],
        env: &Rc<RefCell<MacroEnv>>,
        span: Span,
    ) -> Result<Option<MacroVal>, Diagnostic> {
        if let Some(id) = self.syms.lookup(name) {
            if MacroEnv::contains(env, id) {
                return Ok(None);
            }
        }
        let is_builtin = matches!(
            name,
            "list"
                | "cons"
                | "car"
                | "cdr"
                | "cadr"
                | "caddr"
                | "nth"
                | "append"
                | "null?"
                | "pair?"
                | "list?"
                | "symbol?"
                | "string?"
                | "int?"
                | "bool?"
                | "length"
                | "map"
                | "filter"
                | "fold"
                | "reverse"
                | "syntax->datum"
                | "datum->syntax"
                | "syntax->list"
                | "identifier?"
                | "free-identifier=?"
                | "bound-identifier=?"
                | "gensym"
                | "symbol->string"
                | "string->symbol"
                | "string-concat"
                | "string=?"
                | "string-byte-length"
                | "string-slice"
                | "i64->string"
                | "string->i64"
                | "+"
                | "-"
                | "*"
                | "/"
                | "%"
                | "="
                | "!="
                | "<"
                | ">"
                | "<="
                | ">="
                | "equal?"
                | "not"
                | "cell"
                | "cell-get"
                | "cell-set!"
                | "vec-new"
                | "vec-len"
                | "vec-push!"
                | "vec-pop!"
                | "vec-get"
                | "vec-set!"
                | "vec-clear!"
                | "hash-map-new"
                | "hash-map-len"
                | "hash-map-get"
                | "hash-map-set!"
                | "hash-map-has?"
                | "hash-map-remove!"
                | "compile-time-target"
                | "compile-time-read-file"
        );
        if !is_builtin {
            return Ok(None);
        }

        let mut args = Vec::with_capacity(arg_exprs.len());
        for a in arg_exprs {
            args.push(self.eval_value(a, env)?);
        }

        let res = match name {
            "list" => MacroVal::List(args),
            "cons" => {
                if args.len() != 2 {
                    return Err(Diagnostic::error("`cons` expects 2 arguments").with_span(span, ""));
                }
                let head = args[0].clone();
                let mut out = vec![head];
                match &args[1] {
                    MacroVal::List(xs) => out.extend(xs.iter().cloned()),
                    MacroVal::Unit => {}
                    MacroVal::Syntax(s) => {
                        if let Some(xs) = s.as_list() {
                            out.extend(xs.iter().cloned().map(MacroVal::Syntax));
                        }
                    }
                    other => out.push(other.clone()),
                }
                MacroVal::List(out)
            }
            "car" => match args.first() {
                Some(MacroVal::List(xs)) if !xs.is_empty() => xs[0].clone(),
                Some(MacroVal::Syntax(s)) => match s.as_list() {
                    Some(xs) if !xs.is_empty() => MacroVal::Syntax(xs[0].clone()),
                    _ => return Err(Diagnostic::error("`car` on empty syntax").with_span(span, "")),
                },
                _ => return Err(Diagnostic::error("`car` expects non-empty list").with_span(span, "")),
            },
            "cdr" => match args.first() {
                Some(MacroVal::List(xs)) if !xs.is_empty() => MacroVal::List(xs[1..].to_vec()),
                Some(MacroVal::Syntax(s)) => match s.as_list() {
                    Some(xs) if !xs.is_empty() => MacroVal::List(
                        xs[1..].iter().cloned().map(MacroVal::Syntax).collect(),
                    ),
                    _ => return Err(Diagnostic::error("`cdr` on empty syntax").with_span(span, "")),
                },
                _ => return Err(Diagnostic::error("`cdr` expects non-empty list").with_span(span, "")),
            },
            "cadr" => match args.first() {
                Some(MacroVal::List(xs)) if xs.len() >= 2 => xs[1].clone(),
                Some(MacroVal::Syntax(s)) => match s.as_list() {
                    Some(xs) if xs.len() >= 2 => MacroVal::Syntax(xs[1].clone()),
                    _ => return Err(Diagnostic::error("`cadr` requires at least 2 elements").with_span(span, "")),
                },
                _ => return Err(Diagnostic::error("`cadr` expects a list").with_span(span, "")),
            },
            "caddr" => match args.first() {
                Some(MacroVal::List(xs)) if xs.len() >= 3 => xs[2].clone(),
                Some(MacroVal::Syntax(s)) => match s.as_list() {
                    Some(xs) if xs.len() >= 3 => MacroVal::Syntax(xs[2].clone()),
                    _ => return Err(Diagnostic::error("`caddr` requires at least 3 elements").with_span(span, "")),
                },
                _ => return Err(Diagnostic::error("`caddr` expects a list").with_span(span, "")),
            },
            "nth" => match args.as_slice() {
                [MacroVal::List(xs), MacroVal::Int(idx)] if *idx >= 0 && (*idx as usize) < xs.len() => {
                    xs[*idx as usize].clone()
                }
                [MacroVal::Syntax(s), MacroVal::Int(idx)] => match s.as_list() {
                    Some(xs) if *idx >= 0 && (*idx as usize) < xs.len() => MacroVal::Syntax(xs[*idx as usize].clone()),
                    _ => return Err(Diagnostic::error("`nth` index out of bounds").with_span(span, "")),
                },
                _ => return Err(Diagnostic::error("`nth` expects `(nth list index)`").with_span(span, "")),
            },
            "append" => {
                let mut out = Vec::new();
                for a in args {
                    match a {
                        MacroVal::List(xs) => out.extend(xs),
                        MacroVal::Unit => {}
                        MacroVal::Syntax(s) => {
                            if let Some(xs) = s.as_list() {
                                out.extend(xs.iter().cloned().map(MacroVal::Syntax));
                            }
                        }
                        other => out.push(other),
                    }
                }
                MacroVal::List(out)
            }
            "null?" => {
                let empty = match args.first() {
                    Some(MacroVal::Unit) => true,
                    Some(MacroVal::List(xs)) => xs.is_empty(),
                    Some(MacroVal::Syntax(s)) => s.is_nil(),
                    Some(MacroVal::Datum(Datum::Nil)) => true,
                    _ => false,
                };
                MacroVal::Bool(empty)
            }
            "pair?" => {
                let is_p = match args.first() {
                    Some(MacroVal::List(xs)) => !xs.is_empty(),
                    Some(MacroVal::Syntax(s)) => matches!(s.kind(), SyntaxKind::List(xs) if !xs.is_empty()),
                    Some(MacroVal::Datum(Datum::Pair(_, _))) => true,
                    _ => false,
                };
                MacroVal::Bool(is_p)
            }
            "list?" => MacroVal::Bool(matches!(
                args.first(),
                Some(MacroVal::List(_) | MacroVal::Unit)
                    | Some(MacroVal::Syntax(_)) if matches!(args.first(), Some(MacroVal::List(_) | MacroVal::Unit))
                        || matches!(args.first(), Some(MacroVal::Syntax(s)) if s.as_list().is_some() || s.is_nil())
            )),
            "symbol?" => MacroVal::Bool(matches!(
                args.first(),
                Some(MacroVal::Symbol(_) | MacroVal::Datum(Datum::Symbol(_)))
            )),
            "string?" => MacroVal::Bool(matches!(args.first(), Some(MacroVal::String(_)))),
            "int?" => MacroVal::Bool(matches!(args.first(), Some(MacroVal::Int(_) | MacroVal::BigInt(_)))),
            "bool?" => MacroVal::Bool(matches!(args.first(), Some(MacroVal::Bool(_)))),
            "length" => {
                if args.len() != 1 {
                    return Err(Diagnostic::error("`length` expects 1 argument").with_span(span, ""));
                }
                let n = match &args[0] {
                    MacroVal::List(xs) => xs.len() as i64,
                    MacroVal::Syntax(s) if s.is_nil() => 0,
                    MacroVal::Syntax(s) => match s.as_list() {
                        Some(xs) => xs.len() as i64,
                        None => return Err(Diagnostic::error("`length` expects a list or syntax list").with_span(span, "")),
                    },
                    MacroVal::Unit => 0,
                    _ => return Err(Diagnostic::error("`length` expects a list or syntax list").with_span(span, "")),
                };
                MacroVal::Int(n)
            }
            "reverse" => {
                if args.len() != 1 {
                    return Err(Diagnostic::error("`reverse` expects 1 argument").with_span(span, ""));
                }
                match &args[0] {
                    MacroVal::List(xs) => {
                        let mut v = xs.clone();
                        v.reverse();
                        MacroVal::List(v)
                    }
                    MacroVal::Unit => MacroVal::List(vec![]),
                    MacroVal::Syntax(s) if s.is_nil() => MacroVal::List(vec![]),
                    MacroVal::Syntax(s) => match s.as_list() {
                        Some(xs) => {
                            let mut v: Vec<MacroVal> = xs.iter().cloned().map(MacroVal::Syntax).collect();
                            v.reverse();
                            MacroVal::List(v)
                        }
                        None => return Err(Diagnostic::error("`reverse` expects a list").with_span(span, "")),
                    },
                    _ => return Err(Diagnostic::error("`reverse` expects a list").with_span(span, "")),
                }
            }
            "map" => {
                if args.len() != 2 {
                    return Err(Diagnostic::error("`map` expects 2 arguments").with_span(span, ""));
                }
                let f = args[0].clone();
                let items: Vec<MacroVal> = match &args[1] {
                    MacroVal::List(xs) => xs.clone(),
                    MacroVal::Unit => vec![],
                    MacroVal::Syntax(s) if s.is_nil() => vec![],
                    MacroVal::Syntax(s) => match s.as_list() {
                        Some(xs) => xs.iter().cloned().map(MacroVal::Syntax).collect(),
                        None => return Err(Diagnostic::error("`map` second argument must be a list").with_span(span, "")),
                    },
                    _ => return Err(Diagnostic::error("`map` second argument must be a list").with_span(span, "")),
                };
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.apply_closure(f.clone(), vec![item], span)?);
                }
                MacroVal::List(out)
            }
            "filter" => {
                if args.len() != 2 {
                    return Err(Diagnostic::error("`filter` expects 2 arguments").with_span(span, ""));
                }
                let f = args[0].clone();
                let items: Vec<MacroVal> = match &args[1] {
                    MacroVal::List(xs) => xs.clone(),
                    MacroVal::Unit => vec![],
                    MacroVal::Syntax(s) if s.is_nil() => vec![],
                    MacroVal::Syntax(s) => match s.as_list() {
                        Some(xs) => xs.iter().cloned().map(MacroVal::Syntax).collect(),
                        None => return Err(Diagnostic::error("`filter` second argument must be a list").with_span(span, "")),
                    },
                    _ => return Err(Diagnostic::error("`filter` second argument must be a list").with_span(span, "")),
                };
                let mut out = Vec::new();
                for item in items {
                    if self.apply_closure(f.clone(), vec![item.clone()], span)?.expect_bool(span)? {
                        out.push(item);
                    }
                }
                MacroVal::List(out)
            }
            "fold" => {
                if args.len() != 3 {
                    return Err(Diagnostic::error("`fold` expects 3 arguments `(fold f init list)`").with_span(span, ""));
                }
                let f = args[0].clone();
                let mut acc = args[1].clone();
                let items: Vec<MacroVal> = match &args[2] {
                    MacroVal::List(xs) => xs.clone(),
                    MacroVal::Unit => vec![],
                    MacroVal::Syntax(s) if s.is_nil() => vec![],
                    MacroVal::Syntax(s) => match s.as_list() {
                        Some(xs) => xs.iter().cloned().map(MacroVal::Syntax).collect(),
                        None => return Err(Diagnostic::error("`fold` third argument must be a list").with_span(span, "")),
                    },
                    _ => return Err(Diagnostic::error("`fold` third argument must be a list").with_span(span, "")),
                };
                for item in items {
                    acc = self.apply_closure(f.clone(), vec![acc, item], span)?;
                }
                acc
            }
            "syntax->datum" => match args.as_slice() {
                [MacroVal::Syntax(s)] => MacroVal::Datum(s.to_datum()),
                _ => return Err(Diagnostic::error("`syntax->datum` expects one syntax object").with_span(span, "")),
            },
            "datum->syntax" => {
                if args.len() != 2 {
                    return Err(Diagnostic::error("`datum->syntax` expects (ctx datum)").with_span(span, ""));
                }
                let ctx = match &args[0] {
                    MacroVal::Syntax(s) => s.clone(),
                    _ => return Err(Diagnostic::error("`datum->syntax` first arg must be syntax").with_span(span, "")),
                };
                let datum = args[1].to_datum().ok_or_else(|| {
                    Diagnostic::error("`datum->syntax` expects a datum (closures cannot be converted)").with_span(span, "")
                })?;
                MacroVal::Syntax(Syntax::from_datum(&datum, &ctx))
            }
            "syntax->list" => match args.first() {
                Some(MacroVal::Syntax(s)) => {
                    let xs = s.as_list().ok_or_else(|| {
                        Diagnostic::error("`syntax->list` expects a syntax list").with_span(span, "")
                    })?;
                    MacroVal::List(xs.iter().cloned().map(MacroVal::Syntax).collect())
                }
                Some(MacroVal::List(xs)) => MacroVal::List(xs.clone()),
                _ => return Err(Diagnostic::error("`syntax->list` expects syntax").with_span(span, "")),
            },
            "identifier?" => {
                if args.len() != 1 {
                    return Err(Diagnostic::error("`identifier?` expects 1 argument").with_span(span, ""));
                }
                let ok = matches!(&args[0], MacroVal::Syntax(s) if s.is_identifier());
                MacroVal::Bool(ok)
            }
            "free-identifier=?" => match args.as_slice() {
                [MacroVal::Syntax(a), MacroVal::Syntax(b)] => {
                    let eq = match (self.resolve_ident_for_free_eq(a), self.resolve_ident_for_free_eq(b)) {
                        (Some((sa, ra)), Some((sb, rb))) => match (ra, rb) {
                            (Some(ea), Some(eb)) => ea == eb,
                            (None, None) => sa == sb,
                            _ => false,
                        },
                        _ => false,
                    };
                    MacroVal::Bool(eq)
                }
                _ => return Err(Diagnostic::error("`free-identifier=?` expects 2 syntax objects").with_span(span, "")),
            },
            "bound-identifier=?" => match args.as_slice() {
                [MacroVal::Syntax(a), MacroVal::Syntax(b)] => {
                    let eq = match (a.kind(), b.kind()) {
                        (SyntaxKind::Symbol(sa), SyntaxKind::Symbol(sb)) => sa == sb && a.scopes() == b.scopes(),
                        (
                            SyntaxKind::QualifiedSymbol { module: ma, name: na },
                            SyntaxKind::QualifiedSymbol { module: mb, name: nb },
                        ) => ma == mb && na == nb && a.scopes() == b.scopes(),
                        _ => false,
                    };
                    MacroVal::Bool(eq)
                }
                _ => return Err(Diagnostic::error("`bound-identifier=?` expects 2 syntax objects").with_span(span, "")),
            },
            "gensym" => {
                let prefix = match args.first() {
                    Some(MacroVal::String(s)) => s.as_str(),
                    None => "g",
                    _ => return Err(Diagnostic::error("`gensym` expects an optional string prefix").with_span(span, "")),
                };
                *self.gensym_counter += 1;
                let id = self.syms.intern(&format!("__{prefix}${}", *self.gensym_counter));
                MacroVal::Symbol(id)
            }
            "symbol->string" => match args.as_slice() {
                [MacroVal::Symbol(id)] => MacroVal::String(self.syms.resolve(*id).to_owned()),
                [MacroVal::Datum(Datum::Symbol(id))] => {
                    MacroVal::String(self.syms.resolve(*id).to_owned())
                }
                [MacroVal::Syntax(s)] if s.as_symbol().is_some() => {
                    MacroVal::String(self.syms.resolve(s.as_symbol().unwrap()).to_owned())
                }
                _ => return Err(Diagnostic::error("`symbol->string` expects 1 symbol").with_span(span, "")),
            },
            "string->symbol" => match args.as_slice() {
                [MacroVal::String(s)] => MacroVal::Symbol(self.syms.intern(s)),
                _ => return Err(Diagnostic::error("`string->symbol` expects 1 string").with_span(span, "")),
            },
            "string-concat" => {
                let mut out = String::new();
                for a in args {
                    match a {
                        MacroVal::String(s) => out.push_str(&s),
                        _ => return Err(Diagnostic::error("`string-concat` expects string arguments").with_span(span, "")),
                    }
                }
                MacroVal::String(out)
            }
            "string=?" => match args.as_slice() {
                [MacroVal::String(a), MacroVal::String(b)] => MacroVal::Bool(a == b),
                _ => return Err(Diagnostic::error("`string=?` expects 2 strings").with_span(span, "")),
            },
            "string-byte-length" => match args.as_slice() {
                [MacroVal::String(s)] => MacroVal::Int(s.len() as i64),
                _ => return Err(Diagnostic::error("`string-byte-length` expects 1 string").with_span(span, "")),
            },
            "string-slice" => match args.as_slice() {
                [MacroVal::String(s), MacroVal::Int(lo), MacroVal::Int(hi)] => {
                    let lo = *lo as usize;
                    let hi = *hi as usize;
                    if lo <= hi && hi <= s.len() && s.is_char_boundary(lo) && s.is_char_boundary(hi) {
                        MacroVal::String(s[lo..hi].to_owned())
                    } else {
                        return Err(Diagnostic::error("`string-slice` out of bounds or invalid UTF-8 boundary").with_span(span, ""));
                    }
                }
                _ => return Err(Diagnostic::error("`string-slice` expects (string start end)").with_span(span, "")),
            },
            "i64->string" => match args.as_slice() {
                [MacroVal::Int(n)] => MacroVal::String(n.to_string()),
                [MacroVal::BigInt(b)] => MacroVal::String(b.to_string()),
                _ => return Err(Diagnostic::error("`i64->string` expects 1 integer").with_span(span, "")),
            },
            "string->i64" => match args.as_slice() {
                [MacroVal::String(s)] => match s.trim().parse::<i64>() {
                    Ok(v) => MacroVal::Int(v),
                    Err(_) => return Err(Diagnostic::error(format!("`string->i64` invalid integer `{s}`")).with_span(span, "")),
                },
                _ => return Err(Diagnostic::error("`string->i64` expects 1 string").with_span(span, "")),
            },
            "+" => {
                if args.iter().any(|a| matches!(a, MacroVal::Float(_))) {
                    let mut sum = 0.0f64;
                    for a in args {
                        match a {
                            MacroVal::Float(f) => sum += f,
                            MacroVal::Int(i) => sum += i as f64,
                            _ => return Err(Diagnostic::error("`+` expects numeric arguments in macro body").with_span(span, "")),
                        }
                    }
                    MacroVal::Float(sum)
                } else if args.iter().any(|a| matches!(a, MacroVal::BigInt(_))) {
                    let mut sum = BigInt::zero();
                    for a in &args {
                        let Some(b) = a.as_bigint() else {
                            return Err(Diagnostic::error("`+` expects integer arguments in macro body").with_span(span, ""));
                        };
                        sum = &sum + &b;
                    }
                    MacroVal::BigInt(sum)
                } else {
                    let mut sum = 0i64;
                    for a in args {
                        match a {
                            MacroVal::Int(i) => sum = sum.wrapping_add(i),
                            _ => return Err(Diagnostic::error("`+` expects numeric arguments in macro body").with_span(span, "")),
                        }
                    }
                    MacroVal::Int(sum)
                }
            }
            "-" => match args.as_slice() {
                [MacroVal::Int(a), MacroVal::Int(b)] => MacroVal::Int(a.wrapping_sub(*b)),
                [MacroVal::Int(a)] => MacroVal::Int(a.wrapping_neg()),
                [MacroVal::Float(a), MacroVal::Float(b)] => MacroVal::Float(a - b),
                [MacroVal::Float(a)] => MacroVal::Float(-a),
                [a, b] if a.as_bigint().is_some() && b.as_bigint().is_some() => {
                    MacroVal::BigInt(&a.as_bigint().unwrap() - &b.as_bigint().unwrap())
                }
                [a] if a.as_bigint().is_some() => MacroVal::BigInt(-a.as_bigint().unwrap()),
                _ => return Err(Diagnostic::error("`-` expects 1 or 2 numeric arguments in macro body").with_span(span, "")),
            },
            "*" => {
                if args.iter().any(|a| matches!(a, MacroVal::Float(_))) {
                    let mut prod = 1.0f64;
                    for a in args {
                        match a {
                            MacroVal::Float(f) => prod *= f,
                            MacroVal::Int(i) => prod *= i as f64,
                            _ => return Err(Diagnostic::error("`*` expects numeric arguments in macro body").with_span(span, "")),
                        }
                    }
                    MacroVal::Float(prod)
                } else if args.iter().any(|a| matches!(a, MacroVal::BigInt(_))) {
                    let mut prod = BigInt::from_i64(1);
                    for a in &args {
                        let Some(b) = a.as_bigint() else {
                            return Err(Diagnostic::error("`*` expects integer arguments in macro body").with_span(span, ""));
                        };
                        prod = &prod * &b;
                    }
                    MacroVal::BigInt(prod)
                } else {
                    let mut prod = 1i64;
                    for a in args {
                        match a {
                            MacroVal::Int(i) => prod = prod.wrapping_mul(i),
                            _ => return Err(Diagnostic::error("`*` expects numeric arguments in macro body").with_span(span, "")),
                        }
                    }
                    MacroVal::Int(prod)
                }
            }
            "/" => match args.as_slice() {
                [MacroVal::Int(_), MacroVal::Int(0)] => {
                    return Err(Diagnostic::error("division by zero in macro body").with_span(span, ""));
                }
                [MacroVal::Int(a), MacroVal::Int(b)] => match a.checked_div(*b) {
                    Some(q) => MacroVal::Int(q),
                    None => {
                        return Err(Diagnostic::error("integer division overflow in macro body")
                            .with_span(span, ""));
                    }
                },
                [MacroVal::Float(a), MacroVal::Float(b)] => MacroVal::Float(a / b),
                [a, b] if a.as_bigint().is_some() && b.as_bigint().is_some() => {
                    let bb = b.as_bigint().unwrap();
                    if bb.is_zero() {
                        return Err(Diagnostic::error("division by zero in macro body").with_span(span, ""));
                    }
                    MacroVal::BigInt(&a.as_bigint().unwrap() / &bb)
                }
                _ => return Err(Diagnostic::error("`/` expects 2 numeric arguments in macro body").with_span(span, "")),
            },
            "%" => match args.as_slice() {
                [MacroVal::Int(_), MacroVal::Int(0)] => {
                    return Err(Diagnostic::error("remainder by zero in macro body").with_span(span, ""));
                }
                [MacroVal::Int(a), MacroVal::Int(b)] => match a.checked_rem(*b) {
                    Some(r) => MacroVal::Int(r),
                    None => {
                        return Err(Diagnostic::error("integer remainder overflow in macro body")
                            .with_span(span, ""));
                    }
                },
                [MacroVal::Float(a), MacroVal::Float(b)] => MacroVal::Float(a % b),
                [a, b] if a.as_bigint().is_some() && b.as_bigint().is_some() => {
                    let bb = b.as_bigint().unwrap();
                    if bb.is_zero() {
                        return Err(Diagnostic::error("remainder by zero in macro body").with_span(span, ""));
                    }
                    MacroVal::BigInt(&a.as_bigint().unwrap() % &bb)
                }
                _ => return Err(Diagnostic::error("`%` expects 2 numeric arguments in macro body").with_span(span, "")),
            },
            "=" | "!=" => {
                let eq = match args.as_slice() {
                    [MacroVal::Int(a), MacroVal::Int(b)] => a == b,
                    [MacroVal::Float(a), MacroVal::Float(b)] => a == b,
                    [a, b] if a.as_bigint().is_some() && b.as_bigint().is_some() => {
                        a.as_bigint().unwrap() == b.as_bigint().unwrap()
                    }
                    [MacroVal::Bool(a), MacroVal::Bool(b)] => a == b,
                    [MacroVal::Char(a), MacroVal::Char(b)] => a == b,
                    [MacroVal::String(a), MacroVal::String(b)] => a == b,
                    [MacroVal::Symbol(a), MacroVal::Symbol(b)] => a == b,
                    _ => {
                        return Err(
                            Diagnostic::error(format!("`{name}` expects 2 matching comparable arguments in macro body"))
                                .with_span(span, ""),
                        );
                    }
                };
                MacroVal::Bool(if name == "=" { eq } else { !eq })
            }
            "equal?" => match args.as_slice() {
                [a, b] => MacroVal::Bool(a.structural_eq(b)),
                _ => return Err(Diagnostic::error("`equal?` expects 2 arguments").with_span(span, "")),
            },
            "<" => match args.as_slice() {
                [MacroVal::Int(a), MacroVal::Int(b)] => MacroVal::Bool(a < b),
                [MacroVal::Float(a), MacroVal::Float(b)] => MacroVal::Bool(a < b),
                [a, b] if a.as_bigint().is_some() && b.as_bigint().is_some() => {
                    MacroVal::Bool(a.as_bigint().unwrap() < b.as_bigint().unwrap())
                }
                _ => return Err(Diagnostic::error("`<` expects 2 numbers in macro body").with_span(span, "")),
            },
            ">" => match args.as_slice() {
                [MacroVal::Int(a), MacroVal::Int(b)] => MacroVal::Bool(a > b),
                [MacroVal::Float(a), MacroVal::Float(b)] => MacroVal::Bool(a > b),
                [a, b] if a.as_bigint().is_some() && b.as_bigint().is_some() => {
                    MacroVal::Bool(a.as_bigint().unwrap() > b.as_bigint().unwrap())
                }
                _ => return Err(Diagnostic::error("`>` expects 2 numbers in macro body").with_span(span, "")),
            },
            "<=" => match args.as_slice() {
                [MacroVal::Int(a), MacroVal::Int(b)] => MacroVal::Bool(a <= b),
                [MacroVal::Float(a), MacroVal::Float(b)] => MacroVal::Bool(a <= b),
                [a, b] if a.as_bigint().is_some() && b.as_bigint().is_some() => {
                    MacroVal::Bool(a.as_bigint().unwrap() <= b.as_bigint().unwrap())
                }
                _ => return Err(Diagnostic::error("`<=` expects 2 numbers in macro body").with_span(span, "")),
            },
            ">=" => match args.as_slice() {
                [MacroVal::Int(a), MacroVal::Int(b)] => MacroVal::Bool(a >= b),
                [MacroVal::Float(a), MacroVal::Float(b)] => MacroVal::Bool(a >= b),
                [a, b] if a.as_bigint().is_some() && b.as_bigint().is_some() => {
                    MacroVal::Bool(a.as_bigint().unwrap() >= b.as_bigint().unwrap())
                }
                _ => return Err(Diagnostic::error("`>=` expects 2 numbers in macro body").with_span(span, "")),
            },
            "not" => {
                if args.len() != 1 {
                    return Err(Diagnostic::error("`not` expects 1 argument").with_span(span, ""));
                }
                MacroVal::Bool(!args[0].expect_bool(span)?)
            }
            "cell" => match args.as_slice() {
                [v] => MacroVal::Cell(Rc::new(RefCell::new(v.clone()))),
                _ => return Err(Diagnostic::error("`cell` expects 1 argument").with_span(span, "")),
            },
            "cell-get" => match args.as_slice() {
                [MacroVal::Cell(c)] => c.borrow().clone(),
                _ => return Err(Diagnostic::error("`cell-get` expects 1 cell").with_span(span, "")),
            },
            "cell-set!" => match args.as_slice() {
                [MacroVal::Cell(c), v] => {
                    *c.borrow_mut() = v.clone();
                    MacroVal::Unit
                }
                _ => return Err(Diagnostic::error("`cell-set!` expects `(cell-set! cell value)`").with_span(span, "")),
            },
            "vec-new" => {
                if !args.is_empty() {
                    return Err(Diagnostic::error("`vec-new` expects 0 arguments").with_span(span, ""));
                }
                MacroVal::Vec(Rc::new(RefCell::new(Vec::new())))
            }
            "vec-len" => match args.as_slice() {
                [MacroVal::Vec(v)] => MacroVal::Int(v.borrow().len() as i64),
                _ => return Err(Diagnostic::error("`vec-len` expects 1 vec").with_span(span, "")),
            },
            "vec-push!" => match args.as_slice() {
                [MacroVal::Vec(v), val] => {
                    v.borrow_mut().push(val.clone());
                    MacroVal::Unit
                }
                _ => return Err(Diagnostic::error("`vec-push!` expects `(vec-push! vec value)`").with_span(span, "")),
            },
            "vec-pop!" => match args.as_slice() {
                [MacroVal::Vec(v)] => v.borrow_mut().pop().ok_or_else(|| {
                    Diagnostic::error("`vec-pop!` on empty vec").with_span(span, "")
                })?,
                _ => return Err(Diagnostic::error("`vec-pop!` expects 1 vec").with_span(span, "")),
            },
            "vec-get" => match args.as_slice() {
                [MacroVal::Vec(v), MacroVal::Int(i)] if *i >= 0 && (*i as usize) < v.borrow().len() => {
                    v.borrow()[*i as usize].clone()
                }
                _ => return Err(Diagnostic::error("`vec-get` out of bounds or invalid args").with_span(span, "")),
            },
            "vec-set!" => match args.as_slice() {
                [MacroVal::Vec(v), MacroVal::Int(i), val] if *i >= 0 && (*i as usize) < v.borrow().len() => {
                    v.borrow_mut()[*i as usize] = val.clone();
                    MacroVal::Unit
                }
                _ => return Err(Diagnostic::error("`vec-set!` out of bounds or invalid args").with_span(span, "")),
            },
            "vec-clear!" => match args.as_slice() {
                [MacroVal::Vec(v)] => {
                    v.borrow_mut().clear();
                    MacroVal::Unit
                }
                _ => return Err(Diagnostic::error("`vec-clear!` expects 1 vec").with_span(span, "")),
            },
            "hash-map-new" => {
                if !args.is_empty() {
                    return Err(Diagnostic::error("`hash-map-new` expects 0 arguments").with_span(span, ""));
                }
                MacroVal::Map(Rc::new(RefCell::new(MacroMap::default())))
            }
            "hash-map-len" => match args.as_slice() {
                [MacroVal::Map(m)] => MacroVal::Int(m.borrow().len() as i64),
                _ => return Err(Diagnostic::error("`hash-map-len` expects 1 hash-map").with_span(span, "")),
            },
            "hash-map-has?" => match args.as_slice() {
                [MacroVal::Map(m), key] => MacroVal::Bool(m.borrow().contains_key(key)),
                _ => return Err(Diagnostic::error("`hash-map-has?` expects `(hash-map-has? map key)`").with_span(span, "")),
            },
            "hash-map-get" => match args.as_slice() {
                [MacroVal::Map(m), key] => m
                    .borrow()
                    .get(key)
                    .ok_or_else(|| Diagnostic::error("`hash-map-get` key not found").with_span(span, ""))?,
                _ => return Err(Diagnostic::error("`hash-map-get` expects `(hash-map-get map key)`").with_span(span, "")),
            },
            "hash-map-set!" => match args.as_slice() {
                [MacroVal::Map(m), key, val] => {
                    m.borrow_mut().insert(key.clone(), val.clone());
                    MacroVal::Unit
                }
                _ => return Err(Diagnostic::error("`hash-map-set!` expects `(hash-map-set! map key value)`").with_span(span, "")),
            },
            "hash-map-remove!" => match args.as_slice() {
                [MacroVal::Map(m), key] => {
                    m.borrow_mut().remove(key);
                    MacroVal::Unit
                }
                _ => return Err(Diagnostic::error("`hash-map-remove!` expects `(hash-map-remove! map key)`").with_span(span, "")),
            },
            "compile-time-target" => {
                if !args.is_empty() {
                    return Err(Diagnostic::error("`compile-time-target` expects 0 arguments").with_span(span, ""));
                }
                MacroVal::String(self.target.triple_str().to_owned())
            }
            "compile-time-read-file" => match args.as_slice() {
                [MacroVal::String(path)] => {
                    let resolved = {
                        let p = Path::new(path);
                        if p.is_relative() {
                            if let Some(dir) = self.base_dir {
                                dir.join(p)
                            } else {
                                p.to_path_buf()
                            }
                        } else {
                            p.to_path_buf()
                        }
                    };
                    let key = resolved.to_string_lossy().into_owned();
                    if let Some((_, bytes)) = self.read_files.iter().find(|(seen, _)| seen == &key) {
                        return Ok(Some(MacroVal::String(
                            String::from_utf8(bytes.clone())
                                .expect("previously validated compile-time input"),
                        )));
                    }
                    let bytes = std::fs::read(&resolved).map_err(|e| {
                        Diagnostic::error(format!("compile-time-read-file failed for `{}`: {e}", resolved.display()))
                            .with_code("E0105")
                            .with_span(span, "")
                    })?;
                    let text = String::from_utf8(bytes.clone()).map_err(|_| {
                        Diagnostic::error(format!("compile-time input `{}` is not valid UTF-8", resolved.display()))
                            .with_span(span, "")
                    })?;
                    self.read_files.push((key, bytes));
                    MacroVal::String(text)
                }
                _ => return Err(Diagnostic::error("`compile-time-read-file` expects 1 path string argument").with_span(span, "")),
            },
            _ => unreachable!(),
        };
        Ok(Some(res))
    }

    fn expand_quasiquote(
        &mut self,
        tmpl: &Syntax,
        depth: usize,
        env: &Rc<RefCell<MacroEnv>>,
    ) -> Result<Datum, Diagnostic> {
        match tmpl.kind() {
            SyntaxKind::List(items) => {
                if !items.is_empty()
                    && let Some(head) = items[0].as_symbol()
                    && MacroEnv::get(env, head).is_none()
                {
                    let hname = self.syms.resolve(head);
                    if hname == "unquote" {
                        if items.len() != 2 {
                            return Err(Diagnostic::error("`unquote` expects exactly 1 argument").with_span(tmpl.span(), ""));
                        }
                        if depth == 0 {
                            let val = self.eval_expr(&items[1], env)?;
                            return val.to_datum().ok_or_else(|| {
                                Diagnostic::error("`unquote` cannot splice a closure into a datum")
                                    .with_span(tmpl.span(), "")
                            });
                        }
                        let inner = self.expand_quasiquote(&items[1], depth - 1, env)?;
                        return Ok(Datum::Pair(
                            Arc::new(Datum::Symbol(head)),
                            Arc::new(Datum::Pair(Arc::new(inner), Arc::new(Datum::Nil))),
                        ));
                    }
                    if hname == "unquote-splicing" {
                        if items.len() != 2 {
                            return Err(Diagnostic::error("`unquote-splicing` expects exactly 1 argument").with_span(tmpl.span(), ""));
                        }
                        if depth == 0 {
                            return Err(Diagnostic::error("`unquote-splicing` is only valid inside a list template").with_span(tmpl.span(), ""));
                        }
                        let inner = self.expand_quasiquote(&items[1], depth - 1, env)?;
                        return Ok(Datum::Pair(
                            Arc::new(Datum::Symbol(head)),
                            Arc::new(Datum::Pair(Arc::new(inner), Arc::new(Datum::Nil))),
                        ));
                    }
                    if hname == "quasiquote" {
                        if items.len() != 2 {
                            return Err(Diagnostic::error("`quasiquote` expects exactly 1 argument").with_span(tmpl.span(), ""));
                        }
                        let inner = self.expand_quasiquote(&items[1], depth + 1, env)?;
                        return Ok(Datum::Pair(
                            Arc::new(Datum::Symbol(head)),
                            Arc::new(Datum::Pair(Arc::new(inner), Arc::new(Datum::Nil))),
                        ));
                    }
                }
                // Evaluate quasiquote elements strictly left-to-right, then build the pair list right-to-left.
                let mut evaluated: Vec<(bool, Datum)> = Vec::with_capacity(items.len());
                for item in items.iter() {
                    if depth == 0
                        && let Some(sub) = item.as_list()
                        && !sub.is_empty()
                        && sub[0].as_symbol().is_some_and(|h| self.syms.resolve(h) == "unquote-splicing" && MacroEnv::get(env, h).is_none())
                    {
                        if sub.len() != 2 {
                            return Err(Diagnostic::error("`unquote-splicing` expects exactly 1 argument").with_span(item.span(), ""));
                        }
                        let val = self.eval_expr(&sub[1], env)?;
                        let spliced = val.to_datum().ok_or_else(|| {
                            Diagnostic::error("`unquote-splicing` expects a list datum")
                                .with_span(item.span(), "")
                        })?;
                        evaluated.push((true, spliced));
                    } else {
                        let elem = self.expand_quasiquote(item, depth, env)?;
                        evaluated.push((false, elem));
                    }
                }
                let mut acc = Datum::Nil;
                for (is_splice, d) in evaluated.into_iter().rev() {
                    if is_splice {
                        acc = append_datum_list(d, acc);
                    } else {
                        acc = Datum::Pair(Arc::new(d), Arc::new(acc));
                    }
                }
                Ok(acc)
            }
            SyntaxKind::DottedList(items, tail) => {
                let mut evaluated: Vec<(bool, Datum)> = Vec::with_capacity(items.len());
                for item in items.iter() {
                    if depth == 0
                        && let Some(sub) = item.as_list()
                        && !sub.is_empty()
                        && sub[0].as_symbol().is_some_and(|h| self.syms.resolve(h) == "unquote-splicing" && MacroEnv::get(env, h).is_none())
                    {
                        if sub.len() != 2 {
                            return Err(Diagnostic::error("`unquote-splicing` expects exactly 1 argument").with_span(item.span(), ""));
                        }
                        let val = self.eval_expr(&sub[1], env)?;
                        let spliced = val.to_datum().ok_or_else(|| {
                            Diagnostic::error("`unquote-splicing` expects a list datum")
                                .with_span(item.span(), "")
                        })?;
                        evaluated.push((true, spliced));
                    } else {
                        let elem = self.expand_quasiquote(item, depth, env)?;
                        evaluated.push((false, elem));
                    }
                }
                let mut acc = self.expand_quasiquote(tail, depth, env)?;
                for (is_splice, d) in evaluated.into_iter().rev() {
                    if is_splice {
                        acc = append_datum_list(d, acc);
                    } else {
                        acc = Datum::Pair(Arc::new(d), Arc::new(acc));
                    }
                }
                Ok(acc)
            }
            _ => Ok(tmpl.to_datum()),
        }
    }

    fn expand_quasisyntax_items(
        &mut self,
        items: &[Syntax],
        depth: usize,
        env: &Rc<RefCell<MacroEnv>>,
    ) -> Result<Vec<Syntax>, Diagnostic> {
        let mut out = Vec::with_capacity(items.len());
        for item in items.iter() {
            if depth == 0
                && let Some(sub) = item.as_list()
                && !sub.is_empty()
                && let Some(h) = sub[0].as_symbol()
                && self.syms.resolve(h) == "unsyntax-splicing"
                && MacroEnv::get(env, h).is_none()
            {
                if sub.len() != 2 {
                    return Err(Diagnostic::error("`unsyntax-splicing` expects exactly 1 argument").with_span(item.span(), ""));
                }
                let val = self.eval_expr(&sub[1], env)?;
                match val {
                    MacroVal::List(xs) => {
                        for x in xs {
                            out.push(x.as_syntax(item.span(), item.scopes())?);
                        }
                    }
                    MacroVal::Syntax(s) => {
                        if let Some(xs) = s.as_list() {
                            out.extend(xs.iter().cloned());
                        } else if !s.is_nil() {
                            out.push(s);
                        }
                    }
                    MacroVal::Unit => {}
                    other => out.push(other.as_syntax(item.span(), item.scopes())?),
                }
                continue;
            }
            out.push(self.expand_quasisyntax(item, depth, env)?);
        }
        Ok(out)
    }

    fn expand_quasisyntax(
        &mut self,
        tmpl: &Syntax,
        depth: usize,
        env: &Rc<RefCell<MacroEnv>>,
    ) -> Result<Syntax, Diagnostic> {
        match tmpl.kind() {
            SyntaxKind::List(items) => {
                if !items.is_empty()
                    && let Some(head) = items[0].as_symbol()
                    && MacroEnv::get(env, head).is_none()
                {
                    let hname = self.syms.resolve(head);
                    if hname == "unsyntax" {
                        if items.len() != 2 {
                            return Err(Diagnostic::error("`unsyntax` expects exactly 1 argument").with_span(tmpl.span(), ""));
                        }
                        if depth == 0 {
                            let val = self.eval_expr(&items[1], env)?;
                            return val.as_syntax(tmpl.span(), tmpl.scopes());
                        }
                        let inner = self.expand_quasisyntax(&items[1], depth - 1, env)?;
                        return Ok(Syntax::list(
                            vec![items[0].clone(), inner],
                            tmpl.span(),
                            tmpl.origin(),
                            tmpl.scopes().clone(),
                        ));
                    }
                    if hname == "unsyntax-splicing" {
                        if items.len() != 2 {
                            return Err(Diagnostic::error("`unsyntax-splicing` expects exactly 1 argument").with_span(tmpl.span(), ""));
                        }
                        if depth == 0 {
                            return Err(Diagnostic::error("`unsyntax-splicing` is only valid inside a list template").with_span(tmpl.span(), ""));
                        }
                        let inner = self.expand_quasisyntax(&items[1], depth - 1, env)?;
                        return Ok(Syntax::list(
                            vec![items[0].clone(), inner],
                            tmpl.span(),
                            tmpl.origin(),
                            tmpl.scopes().clone(),
                        ));
                    }
                    if hname == "quasisyntax" {
                        if items.len() != 2 {
                            return Err(Diagnostic::error("`quasisyntax` expects exactly 1 argument").with_span(tmpl.span(), ""));
                        }
                        let inner = self.expand_quasisyntax(&items[1], depth + 1, env)?;
                        return Ok(Syntax::list(
                            vec![items[0].clone(), inner],
                            tmpl.span(),
                            tmpl.origin(),
                            tmpl.scopes().clone(),
                        ));
                    }
                }
                let out = self.expand_quasisyntax_items(items, depth, env)?;
                Ok(Syntax::list(out, tmpl.span(), tmpl.origin(), tmpl.scopes().clone()))
            }
            SyntaxKind::DottedList(items, tail) => {
                let mut out = self.expand_quasisyntax_items(items, depth, env)?;
                let new_tail = self.expand_quasisyntax(tail, depth, env)?;
                if out.is_empty() {
                    return Ok(new_tail);
                }
                match new_tail.kind() {
                    SyntaxKind::Nil => Ok(Syntax::list(out, tmpl.span(), tmpl.origin(), tmpl.scopes().clone())),
                    SyntaxKind::List(rest) => {
                        out.extend(rest.iter().cloned());
                        Ok(Syntax::list(out, tmpl.span(), tmpl.origin(), tmpl.scopes().clone()))
                    }
                    SyntaxKind::DottedList(rest, end) => {
                        out.extend(rest.iter().cloned());
                        Ok(Syntax::new(
                            SyntaxKind::DottedList(Arc::from(out), end.clone()),
                            tmpl.span(),
                            tmpl.origin(),
                            tmpl.scopes().clone(),
                        ))
                    }
                    _ => Ok(Syntax::new(
                        SyntaxKind::DottedList(Arc::from(out), new_tail),
                        tmpl.span(),
                        tmpl.origin(),
                        tmpl.scopes().clone(),
                    )),
                }
            }
            _ => Ok(tmpl.clone()),
        }
    }
}

fn append_datum_list(head: Datum, tail: Datum) -> Datum {
    match head {
        Datum::Nil => tail,
        Datum::Pair(car, cdr) => Datum::Pair(car, Arc::new(append_datum_list((*cdr).clone(), tail))),
        other => Datum::Pair(Arc::new(other), Arc::new(tail)),
    }
}
