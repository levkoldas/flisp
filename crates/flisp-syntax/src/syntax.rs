use crate::datum::{Datum, FloatSuffix, IntSuffix};
use crate::scope::{ScopeId, ScopeSet};
use flisp_common::{BigInt, OriginId, Span, SymbolId, SymbolInterner};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum SyntaxKind {
    Nil,
    Bool(bool),
    Char(char),
    Int(BigInt, IntSuffix),
    Float(f64, FloatSuffix),
    String(Arc<str>),
    Symbol(SymbolId),
    QualifiedSymbol {
        module: SymbolId,
        name: SymbolId,
    },
    List(Arc<[Syntax]>),
    DottedList(Arc<[Syntax]>, Syntax),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IdentifierName {
    Plain(SymbolId),
    Qualified(SymbolId, SymbolId),
}

impl SyntaxKind {
    fn identifier_name(&self) -> Option<IdentifierName> {
        match self {
            Self::Symbol(name) => Some(IdentifierName::Plain(*name)),
            Self::QualifiedSymbol { module, name } => Some(IdentifierName::Qualified(*module, *name)),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SyntaxNode {
    pub kind: SyntaxKind,
    pub span: Span,
    pub origin: OriginId,
    pub scopes: ScopeSet,
    /// Optional resolved binding identity (preserved through eval / expansion).
    pub resolved: Option<u32>,
}

/// Scoped syntax object carrying Datum structure, source span, macro provenance, and lexical scopes.
#[derive(Clone, Debug)]
pub struct Syntax(pub Arc<SyntaxNode>);

impl Syntax {
    pub fn new(kind: SyntaxKind, span: Span, origin: OriginId, scopes: ScopeSet) -> Self {
        Self(Arc::new(SyntaxNode {
            kind,
            span,
            origin,
            scopes,
            resolved: None,
        }))
    }

    pub fn dummy(kind: SyntaxKind) -> Self {
        Self::new(kind, Span::DUMMY, OriginId::DUMMY, ScopeSet::empty())
    }

    pub fn symbol(sym: SymbolId, span: Span, origin: OriginId, scopes: ScopeSet) -> Self {
        Self::new(SyntaxKind::Symbol(sym), span, origin, scopes)
    }

    pub fn list(items: Vec<Syntax>, span: Span, origin: OriginId, scopes: ScopeSet) -> Self {
        if items.is_empty() {
            Self::new(SyntaxKind::Nil, span, origin, scopes)
        } else {
            Self::new(SyntaxKind::List(Arc::from(items)), span, origin, scopes)
        }
    }

    #[inline]
    pub fn kind(&self) -> &SyntaxKind {
        &self.0.kind
    }

    #[inline]
    pub fn span(&self) -> Span {
        self.0.span
    }

    #[inline]
    pub fn origin(&self) -> OriginId {
        self.0.origin
    }

    #[inline]
    pub fn scopes(&self) -> &ScopeSet {
        &self.0.scopes
    }

    #[inline]
    pub fn resolved(&self) -> Option<u32> {
        self.0.resolved
    }

    pub fn with_resolved(&self, binding_id: u32) -> Self {
        let mut node = (*self.0).clone();
        node.resolved = Some(binding_id);
        Self(Arc::new(node))
    }

    pub fn with_origin(&self, origin: OriginId) -> Self {
        let kind = match &self.0.kind {
            SyntaxKind::List(xs) => {
                SyntaxKind::List(xs.iter().map(|x| x.with_origin(origin)).collect())
            }
            SyntaxKind::DottedList(xs, tail) => SyntaxKind::DottedList(
                xs.iter().map(|x| x.with_origin(origin)).collect(),
                tail.with_origin(origin),
            ),
            other => other.clone(),
        };
        Self(Arc::new(SyntaxNode {
            kind,
            span: self.0.span,
            origin,
            scopes: self.0.scopes.clone(),
            resolved: self.0.resolved,
        }))
    }

    /// Recursively adds a scope to this syntax tree.
    pub fn add_scope(&self, scope: ScopeId) -> Self {
        self.map_scopes(|scopes| scopes.add(scope))
    }

    /// Recursively flips (symmetric difference) a scope across this syntax tree (Flatt's hygiene).
    pub fn flip_scope(&self, scope: ScopeId) -> Self {
        self.map_scopes(|scopes| scopes.flip(scope))
    }

    /// Recursively stamps a set of scopes onto this syntax tree.
    pub fn add_scopes(&self, scopes: &ScopeSet) -> Self {
        if scopes.is_empty() {
            return self.clone();
        }
        self.map_scopes(|old| old.union(scopes))
    }

    fn map_scopes(&self, mut map: impl FnMut(&ScopeSet) -> ScopeSet) -> Self {
        // Most of a syntax tree shares one context. Reuse its transformed
        // immutable set without allocating a cache or one set per node.
        let mut previous: Option<(ScopeSet, ScopeSet)> = None;
        self.map_scopes_inner(&mut |scopes| {
            if let Some((before, after)) = &previous
                && before == scopes
            {
                return after.clone();
            }
            let after = map(scopes);
            previous = Some((scopes.clone(), after.clone()));
            after
        })
    }

    fn map_scopes_inner(&self, map: &mut impl FnMut(&ScopeSet) -> ScopeSet) -> Self {
        let scopes = map(&self.0.scopes);
        let kind = match &self.0.kind {
            SyntaxKind::List(xs) => {
                SyntaxKind::List(xs.iter().map(|x| x.map_scopes_inner(map)).collect())
            }
            SyntaxKind::DottedList(xs, tail) => SyntaxKind::DottedList(
                xs.iter().map(|x| x.map_scopes_inner(map)).collect(),
                tail.map_scopes_inner(map),
            ),
            other => other.clone(),
        };
        Self(Arc::new(SyntaxNode {
            kind,
            span: self.0.span,
            origin: self.0.origin,
            scopes,
            resolved: self.0.resolved,
        }))
    }

    pub fn as_symbol(&self) -> Option<SymbolId> {
        match &self.0.kind {
            SyntaxKind::Symbol(id) => Some(*id),
            _ => None,
        }
    }

    pub fn is_identifier(&self) -> bool {
        self.kind().identifier_name().is_some()
    }

    /// Compare reified lexical identities, or spellings for two unresolved names.
    pub fn free_identifier_eq(&self, other: &Self) -> bool {
        let (Some(a), Some(b)) = (self.kind().identifier_name(), other.kind().identifier_name()) else {
            return false;
        };
        match (self.resolved(), other.resolved()) {
            (Some(left), Some(right)) => left == right,
            (None, None) => a == b,
            _ => false,
        }
    }

    /// Compare names as prospective binders, independently of current bindings.
    pub fn bound_identifier_eq(&self, other: &Self) -> bool {
        self.kind().identifier_name().is_some_and(|name| {
            other.kind().identifier_name() == Some(name) && self.scopes() == other.scopes()
        })
    }

    pub fn as_list(&self) -> Option<&[Syntax]> {
        match &self.0.kind {
            SyntaxKind::Nil => Some(&[]),
            SyntaxKind::List(xs) => Some(xs),
            _ => None,
        }
    }

    pub fn is_nil(&self) -> bool {
        matches!(self.0.kind, SyntaxKind::Nil)
    }

    /// Strip lexical scopes and source metadata to obtain an ordinary `Datum`.
    pub fn to_datum(&self) -> Datum {
        match &self.0.kind {
            SyntaxKind::Nil => Datum::Nil,
            SyntaxKind::Bool(b) => Datum::Bool(*b),
            SyntaxKind::Char(c) => Datum::Char(*c),
            SyntaxKind::Int(v, s) => Datum::Int(v.clone(), *s),
            SyntaxKind::Float(v, s) => Datum::Float(*v, *s),
            SyntaxKind::String(s) => Datum::String(s.clone()),
            SyntaxKind::Symbol(id) => Datum::Symbol(*id),
            SyntaxKind::QualifiedSymbol { module, name } => Datum::QualifiedSymbol {
                module: *module,
                name: *name,
            },
            SyntaxKind::List(xs) => Datum::list(xs.iter().map(|x| x.to_datum())),
            SyntaxKind::DottedList(xs, tail) => {
                Datum::dotted_list(xs.iter().map(|x| x.to_datum()), tail.to_datum())
            }
        }
    }

    /// Construct syntax inheriting the context's scopes and source location.
    /// Detached evaluation has no original binding table, so carry the
    /// context identifier's resolved identity for occurrences of that name.
    pub fn from_datum(datum: &Datum, ctx: &Syntax) -> Syntax {
        let binding = ctx.kind().identifier_name().zip(ctx.resolved());
        Self::from_datum_in(datum, ctx.span(), ctx.origin(), ctx.scopes(), binding)
    }

    pub fn from_datum_parts(
        datum: &Datum,
        span: Span,
        origin: OriginId,
        scopes: &ScopeSet,
    ) -> Syntax {
        Self::from_datum_in(datum, span, origin, scopes, None)
    }

    fn from_datum_in(
        datum: &Datum,
        span: Span,
        origin: OriginId,
        scopes: &ScopeSet,
        binding: Option<(IdentifierName, u32)>,
    ) -> Syntax {
        let kind = match datum {
            Datum::Nil => SyntaxKind::Nil,
            Datum::Bool(b) => SyntaxKind::Bool(*b),
            Datum::Char(c) => SyntaxKind::Char(*c),
            Datum::Int(v, s) => SyntaxKind::Int(v.clone(), *s),
            Datum::Float(v, s) => SyntaxKind::Float(*v, *s),
            Datum::String(s) => SyntaxKind::String(s.clone()),
            Datum::Symbol(id) => SyntaxKind::Symbol(*id),
            Datum::QualifiedSymbol { module, name } => SyntaxKind::QualifiedSymbol {
                module: *module,
                name: *name,
            },
            Datum::Pair(_, _) => {
                let mut items = Vec::new();
                let mut cur = datum;
                let tail = loop {
                    match cur {
                        Datum::Pair(car, cdr) => {
                            items.push(Self::from_datum_in(car, span, origin, scopes, binding));
                            cur = cdr;
                        }
                        Datum::Nil => break None,
                        other => break Some(Self::from_datum_in(other, span, origin, scopes, binding)),
                    }
                };
                match tail {
                    None => SyntaxKind::List(Arc::from(items)),
                    Some(t) => SyntaxKind::DottedList(Arc::from(items), t),
                }
            }
        };
        let resolved = binding.filter(|(name, _)| kind.identifier_name() == Some(*name)).map(|(_, id)| id);
        Self(Arc::new(SyntaxNode { kind, span, origin, scopes: scopes.clone(), resolved }))
    }

    pub fn print(&self, syms: &SymbolInterner) -> String {
        self.to_datum().print(syms)
    }
}
