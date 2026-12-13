use flisp_common::{Diagnostic, Span, SymbolId, SymbolInterner};
use flisp_ir::{BindingId, Intrinsic, ProtocolId, TypeId, TypeParamKind};
use flisp_syntax::{ScopeId, ScopeSet};
use std::collections::HashMap;

/// Compiler-recognized core forms identified by binding identity (NOT spelling).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CoreForm {
    If,
    Fn,
    LetVal,
    LetRec,
    Begin,
    Def,
    Defn,
    Let,
    LetStar,
    Loop,
    Recur,
    When,
    Unless,
    Cond,
    And,
    Or,
    While,
    For,
    DefMacro,
    Quote,
    Quasiquote,
    Syntax,
    Quasisyntax,
    The,
    Data,
    Record,
    Opaque,
    DefType,
    DefProtocol,
    DefImpl,
    Match,
    Raise,
    Try,
    WithDelimiter,
    CallCC,
    WithExtent,
    WithResource,
    WithScratch,
    WithTaskScope,
    Vau,
    Operate,
    CaptureEnv,
    TryCast,
    Expect,
    Export,
    Import,
    ImportSyntax,
    Module,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct MacroId(pub u32);

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BindingEntry {
    Core(CoreForm),
    Intrinsic(Intrinsic),
    Local(BindingId),
    Global(BindingId),
    Macro(MacroId),
    Type(TypeId),
    TypeFunction(usize),
    TypeParameter(SymbolId),
    ConstParameter { name: SymbolId, kind: TypeParamKind },
    Protocol(ProtocolId),
    ProtocolMethod {
        proto_id: ProtocolId,
        method_idx: usize,
        binding_id: BindingId,
    },
    RecordCtor(TypeId),
    FieldGet(TypeId, usize),
    FieldSet(TypeId, usize),
    VariantCtor {
        type_id: TypeId,
        tag: u32,
        arity: usize,
    },
}

#[derive(Clone, Debug)]
struct ScopedBinding {
    scopes: ScopeSet,
    entry: BindingEntry,
}

/// Flatt's Sets-of-Scopes binding store, indexed by `(max_scope, symbol)` (Racket's
/// scope-attached binding table representation) so `resolve` runs in O(|use_scopes|)
/// independent of total compilation-unit size.
#[derive(Clone, Debug, Default)]
pub struct BindingStore {
    by_scope: HashMap<(Option<ScopeId>, SymbolId), Vec<ScopedBinding>>,
    scope_symbols: HashMap<Option<ScopeId>, Vec<SymbolId>>,
    has_empty_scope_bindings: bool,
    next_binding_id: u32,
}

impl BindingStore {
    pub fn new() -> Self {
        Self {
            by_scope: HashMap::new(),
            scope_symbols: HashMap::new(),
            has_empty_scope_bindings: false,
            next_binding_id: 1,
        }
    }

    pub fn fresh_binding_id(&mut self) -> BindingId {
        let id = BindingId(self.next_binding_id);
        self.next_binding_id += 1;
        id
    }

    pub(crate) fn seed_binding_ids(&mut self, next: u32) {
        self.next_binding_id = next;
    }

    pub(crate) fn binding_cursor(&self) -> u32 {
        self.next_binding_id
    }

    pub fn add(&mut self, sym: SymbolId, scopes: ScopeSet, entry: BindingEntry) {
        let key_scope = scopes.as_slice().last().copied();
        if key_scope.is_none() {
            self.has_empty_scope_bindings = true;
        }
        let is_new_bucket = !self.by_scope.contains_key(&(key_scope, sym));
        let list = self.by_scope.entry((key_scope, sym)).or_default();
        if is_new_bucket {
            self.scope_symbols.entry(key_scope).or_default().push(sym);
        }
        if let Some(existing) = list.iter_mut().find(|b| b.scopes == scopes) {
            existing.entry = entry;
            return;
        }
        list.push(ScopedBinding { scopes, entry });
    }

    /// Return all top-level bindings in `target_scope` whose scope set is a subset of
    /// `allowed_scopes` (excluding hygienically-private macro-introduced bindings).
    /// Returns entries in deterministic insertion order.
    pub fn entries_in_module_scope(
        &self,
        target_scope: ScopeId,
        allowed_scopes: &ScopeSet,
    ) -> Vec<(SymbolId, BindingEntry)> {
        let mut out = Vec::new();
        let Some(syms) = self.scope_symbols.get(&Some(target_scope)) else {
            return out;
        };
        for &sym in syms {
            if let Some(list) = self.by_scope.get(&(Some(target_scope), sym)) {
                for sb in list {
                    if sb.scopes.contains(target_scope)
                        && sb.scopes.is_subset_of(allowed_scopes)
                        && !matches!(
                            sb.entry,
                            BindingEntry::Local(_)
                                | BindingEntry::TypeParameter(_)
                                | BindingEntry::ConstParameter { .. }
                        )
                    {
                        out.push((sym, sb.entry.clone()));
                    }
                }
            }
        }
        out
    }

    /// Collect all type/constructor/accessor/variant bindings visible in `use_scopes`
    /// in O(|bindings in use_scopes|) without scanning unrelated modules or allocating names.
    pub fn visible_type_entries(&self, use_scopes: &ScopeSet) -> Vec<(SymbolId, BindingEntry)> {
        let mut seen_syms = std::collections::HashSet::new();
        let mut out = Vec::new();
        let check_scope = |scope_key: Option<ScopeId>,
                           seen_syms: &mut std::collections::HashSet<SymbolId>,
                           out: &mut Vec<(SymbolId, BindingEntry)>| {
            let Some(syms) = self.scope_symbols.get(&scope_key) else {
                return;
            };
            for &sym in syms {
                let Some(bucket) = self.by_scope.get(&(scope_key, sym)) else {
                    continue;
                };
                for sb in bucket {
                    if !sb.scopes.is_subset_of(use_scopes) {
                        continue;
                    }
                    if matches!(
                        sb.entry,
                        BindingEntry::Type(_)
                            | BindingEntry::RecordCtor(_)
                            | BindingEntry::FieldGet(_, _)
                            | BindingEntry::FieldSet(_, _)
                            | BindingEntry::VariantCtor { .. }
                    ) && seen_syms.insert(sym)
                    {
                        out.push((sym, sb.entry.clone()));
                    }
                }
            }
        };
        // Iterate from newest (most specific) scope to oldest so inner bindings shadow outer ones.
        for &scope in use_scopes.as_slice().iter().rev() {
            check_scope(Some(scope), &mut seen_syms, &mut out);
        }
        if self.has_empty_scope_bindings {
            check_scope(None, &mut seen_syms, &mut out);
        }
        out
    }

    pub(crate) fn rebase_module_nominals(&mut self, scope: ScopeId, first: usize, tail: &[TypeId]) {
        for binding in self.by_scope.values_mut().flatten().filter(|b| b.scopes.contains(scope)) {
            match &mut binding.entry {
                BindingEntry::Type(id) | BindingEntry::RecordCtor(id) | BindingEntry::FieldGet(id, _)
                | BindingEntry::FieldSet(id, _) | BindingEntry::VariantCtor { type_id: id, .. } => {
                    if let Some(index) = (id.0 as usize).checked_sub(first) {
                        *id = tail[index];
                    }
                }
                _ => {}
            }
        }
    }

    /// Resolve identifier `(sym, use_scopes)` via Flatt's maximal-subset rule in O(|use_scopes|).
    pub fn resolve(
        &self,
        sym: SymbolId,
        use_scopes: &ScopeSet,
        span: Span,
        syms: &SymbolInterner,
    ) -> Result<Option<BindingEntry>, Diagnostic> {
        let mut winner: Option<&ScopedBinding> = None;
        let mut tied = false;
        let mut matched: Vec<&ScopeSet> = Vec::new();
        let keys = self
            .has_empty_scope_bindings
            .then_some(None)
            .into_iter()
            .chain(use_scopes.as_slice().iter().copied().map(Some));
        for key_scope in keys {
            let Some(bucket) = self.by_scope.get(&(key_scope, sym)) else {
                continue;
            };
            for candidate in bucket {
                if !candidate.scopes.is_subset_of(use_scopes) {
                    continue;
                }
                if candidate.scopes.len() == use_scopes.len() {
                    return Ok(Some(candidate.entry.clone()));
                }
                matched.push(&candidate.scopes);
                match winner.map(|w| candidate.scopes.len().cmp(&w.scopes.len())) {
                    None | Some(std::cmp::Ordering::Greater) => {
                        winner = Some(candidate);
                        tied = false;
                    }
                    Some(std::cmp::Ordering::Equal) => tied = true,
                    Some(std::cmp::Ordering::Less) => {}
                }
            }
        }
        let Some(winner) = winner else { return Ok(None) };
        if tied {
            return Err(Diagnostic::error(format!(
                "ambiguous hygienic binding for `{}`",
                syms.resolve(sym)
            ))
            .with_code("E0101")
            .with_span(span, "ambiguous reference"));
        }
        if matched.len() > 1 && matched.iter().any(|other| !other.is_subset_of(&winner.scopes)) {
            return Err(Diagnostic::error(format!(
                "ambiguous hygienic binding for `{}` (incomparable scope sets)",
                syms.resolve(sym)
            ))
            .with_code("E0101")
            .with_span(span, "ambiguous reference"));
        }
        Ok(Some(winner.entry.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_larger_incomparable_binding_is_not_a_winner() {
        let mut store = BindingStore::new();
        let mut symbols = SymbolInterner::new();
        let symbol = symbols.intern("x");
        let scopes = |ids: &[u32]| ScopeSet::from_iter(ids.iter().copied().map(ScopeId));
        store.add(symbol, scopes(&[1, 2]), BindingEntry::Local(BindingId(1)));
        store.add(symbol, scopes(&[3]), BindingEntry::Local(BindingId(2)));
        let used = scopes(&[1, 2, 3, 4]);
        assert!(store.resolve(symbol, &used, Span::DUMMY, &symbols).is_err());
        store.add(symbol, scopes(&[1, 2, 3]), BindingEntry::Local(BindingId(3)));
        assert!(matches!(
            store.resolve(symbol, &used, Span::DUMMY, &symbols),
            Ok(Some(BindingEntry::Local(BindingId(3))))
        ));
    }
}
