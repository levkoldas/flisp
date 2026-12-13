use crate::{FloatWidth, IntWidth, ProtocolId, Type, TypeId, TypedProtocolImpl};
use std::collections::HashMap;
use std::mem::{Discriminant, discriminant};

/// Translate specialized nominal IDs to their original type and type arguments.
/// Before specialization, no translation is needed.
pub type OriginalNominal = (TypeId, Vec<Type>);

/// Recover the arguments of a recursive reference checked before its function's
/// effects were inferred. The provisional and finalized effect rows can differ.
pub fn match_recursive_type_arguments<'a>(
    pattern: &Type,
    target: &'a Type,
    bindings: &mut [Option<&'a Type>],
    original_nominal: &impl Fn(TypeId) -> Option<&'a OriginalNominal>,
) -> bool {
    match_type_pattern(pattern, target, bindings, original_nominal, false)
}

/// Structural type equality honoring `original_nominal` translation and optional effect exactness.
fn types_equivalent<'a>(
    a: &'a Type,
    b: &'a Type,
    original_nominal: &impl Fn(TypeId) -> Option<&'a OriginalNominal>,
    exact_effects: bool,
) -> bool {
    let eq = |x: &'a Type, y: &'a Type| types_equivalent(x, y, original_nominal, exact_effects);
    match (a, b) {
        (Type::Cell(x), Type::Cell(y))
        | (Type::Buffer(x), Type::Buffer(y))
        | (Type::Slice(x), Type::Slice(y))
        | (Type::ReadSlice(x), Type::ReadSlice(y))
        | (Type::FrozenBuffer(x), Type::FrozenBuffer(y))
        | (Type::Continuation(x), Type::Continuation(y))
        | (Type::Channel(x), Type::Channel(y))
        | (Type::Task(x), Type::Task(y)) => eq(x, y),
        (Type::Array { elem: x, len: n }, Type::Array { elem: y, len: m }) => n == m && eq(x, y),
        (Type::ScratchSlice { region: r, elem: x }, Type::ScratchSlice { region: s, elem: y }) => {
            r == s && eq(x, y)
        }
        (
            Type::Fn { params: p, arity: pa, rest: pr, ret: pret, effects: pe },
            Type::Fn { params: t, arity: ta, rest: tr, ret: tret, effects: te },
        ) => {
            (!exact_effects || pe == te)
                && pa == ta
                && p.len() == t.len()
                && p.iter().zip(t).all(|(x, y)| eq(x, y))
                && match (pr, tr) {
                    (None, None) => true,
                    (Some(x), Some(y)) => eq(x, y),
                    _ => false,
                }
                && eq(pret, tret)
        }
        (Type::Named { def: da, args: aa }, Type::Named { def: db, args: ab }) => {
            let (da, aa) = original_nominal(*da).map_or((*da, aa), |(def, args)| (*def, args));
            let (db, ab) = original_nominal(*db).map_or((*db, ab), |(def, args)| (*def, args));
            da == db && aa.len() == ab.len() && aa.iter().zip(ab).all(|(x, y)| eq(x, y))
        }
        _ => a == b,
    }
}

/// One-sided structural matching; generic parameters in the target are rigid.
fn match_type_pattern<'a>(
    pattern: &Type,
    target: &'a Type,
    bindings: &mut [Option<&'a Type>],
    original_nominal: &impl Fn(TypeId) -> Option<&'a OriginalNominal>,
    exact_effects: bool,
) -> bool {
    let mut matches = |p: &Type, t: &'a Type| {
        match_type_pattern(p, t, bindings, original_nominal, exact_effects)
    };
    match (pattern, target) {
        (Type::GenericParam(index), _) => match bindings.get_mut(*index as usize) {
            Some(Some(previous)) => types_equivalent(previous, target, original_nominal, exact_effects),
            Some(slot @ None) => {
                *slot = Some(target);
                true
            }
            None => false,
        },
        (Type::Cell(p), Type::Cell(t))
        | (Type::Buffer(p), Type::Buffer(t))
        | (Type::Slice(p), Type::Slice(t))
        | (Type::ReadSlice(p), Type::ReadSlice(t))
        | (Type::FrozenBuffer(p), Type::FrozenBuffer(t))
        | (Type::Continuation(p), Type::Continuation(t))
        | (Type::Channel(p), Type::Channel(t))
        | (Type::Task(p), Type::Task(t)) => matches(p, t),
        (Type::Array { elem: p, len: n }, Type::Array { elem: t, len: m }) => {
            n == m && matches(p, t)
        }
        (Type::ScratchSlice { region: r, elem: p }, Type::ScratchSlice { region: s, elem: t }) => {
            r == s && matches(p, t)
        }
        (
            Type::Fn { params: p, arity: pa, rest: pr, ret: pret, effects: pe },
            Type::Fn { params: t, arity: ta, rest: tr, ret: tret, effects: te },
        ) => {
            (!exact_effects || pe == te) && pa == ta && p.len() == t.len()
                && p.iter().zip(t).all(|(p, t)| matches(p, t))
                && (match (pr, tr) {
                    (None, None) => true,
                    (Some(p), Some(t)) => matches(p, t),
                    _ => false,
                })
                && matches(pret, tret)
        }
        (Type::Named { def: p, args: pa }, Type::Named { def: t, args: ta }) => {
            let (t, ta) = original_nominal(*t).map_or((*t, ta), |(def, args)| (*def, args));
            *p == t && pa.len() == ta.len()
                && pa.iter().zip(ta).all(|(p, t)| matches(p, t))
        }
        _ => pattern == target,
    }
}

pub enum ProtocolSelection<'decl, 'ty> {
    Missing,
    Unique(&'decl TypedProtocolImpl, Vec<&'ty Type>),
    Ambiguous,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum DispatchHead {
    Named(TypeId),
    Int(IntWidth),
    Float(FloatWidth),
    Array(u64),
    Constructor(Discriminant<Type>),
}

impl DispatchHead {
    fn of<'ty>(
        ty: &Type,
        original_nominal: &impl Fn(TypeId) -> Option<&'ty OriginalNominal>,
    ) -> Option<Self> {
        Some(match ty {
            Type::GenericParam(_) | Type::Var(_) => return None,
            Type::Named { def, .. } => Self::Named(original_nominal(*def).map_or(*def, |orig| orig.0)),
            Type::Int(width) => Self::Int(*width),
            Type::Float(width) => Self::Float(*width),
            Type::Array { len, .. } => Self::Array(*len),
            other => Self::Constructor(discriminant(other)),
        })
    }
}

/// Rough-head index for coherence checking and monomorphic dispatch. A rigid
/// head only needs its own bucket and the bare generic bucket. Full structural
/// matching is still required inside those buckets.
pub struct ProtocolImplIndex<'a> {
    implementations: &'a [TypedProtocolImpl],
    heads: HashMap<(ProtocolId, Option<DispatchHead>), Vec<usize>>,
}

impl<'a> ProtocolImplIndex<'a> {
    pub fn new(implementations: &'a [TypedProtocolImpl]) -> Self {
        let mut heads: HashMap<_, Vec<_>> = HashMap::new();
        for (index, implementation) in implementations.iter().enumerate() {
            let head = DispatchHead::of(&implementation.target_type, &|_| None);
            heads.entry((implementation.proto_id, head)).or_default().push(index);
        }
        Self { implementations, heads }
    }

    fn matching_buckets(&self, protocol: ProtocolId, head: Option<DispatchHead>) -> impl Iterator<Item = &[usize]> {
        [self.heads.get(&(protocol, head)), head.and_then(|_| self.heads.get(&(protocol, None)))]
            .into_iter().flatten().map(Vec::as_slice)
    }

    pub fn earlier_overlap_candidates(&self, index: usize) -> impl Iterator<Item = &'a TypedProtocolImpl> + '_ {
        let implementation = &self.implementations[index];
        let protocol = implementation.proto_id;
        let head = DispatchHead::of(&implementation.target_type, &|_| None);
        let rigid = head.into_iter().flat_map(move |head| self.matching_buckets(protocol, Some(head)))
            .flat_map(move |bucket| bucket.iter().copied().take_while(move |&i| i < index))
            .map(|i| &self.implementations[i]);
        // A bare generic declaration can overlap every head. Walk declarations
        // in source order rather than walking the hash table.
        let blanket = self.implementations[..if head.is_none() { index } else { 0 }]
            .iter().filter(move |imp| imp.proto_id == protocol);
        rigid.chain(blanket)
    }

    pub fn select<'ty>(
        &self,
        protocol: ProtocolId,
        target: &'ty Type,
        original_nominal: &impl Fn(TypeId) -> Option<&'ty OriginalNominal>,
    ) -> ProtocolSelection<'a, 'ty> {
        let mut selected = ProtocolSelection::Missing;
        let head = DispatchHead::of(target, original_nominal);
        let mut bindings = Vec::new();
        for index in self.matching_buckets(protocol, head).flatten().copied() {
            let implementation = &self.implementations[index];
            bindings.clear();
            bindings.resize(implementation.num_type_params, None);
            if match_type_pattern(&implementation.target_type, target, &mut bindings, original_nominal, true)
                && bindings.iter().all(Option::is_some)
            {
                if matches!(selected, ProtocolSelection::Unique(..)) {
                    return ProtocolSelection::Ambiguous;
                }
                let args = std::mem::take(&mut bindings).into_iter()
                    .map(|arg| arg.expect("matched type parameter")).collect();
                selected = ProtocolSelection::Unique(implementation, args);
            }
        }
        selected
    }
}
