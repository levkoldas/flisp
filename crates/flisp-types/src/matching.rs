use crate::unify::Unifier;
use flisp_common::{BigInt, Diagnostic, DiagnosticBag, OriginId, Span, SymbolInterner};
use flisp_ir::{MatchLiteral, MatchLiteralKey, Type, TypeDef, TypeDefKind, TypedPattern};
use std::collections::HashSet;

/// Maranget's usefulness test: specialize on the first constructor, or take
/// the default matrix when the column has an incomplete signature. The latter
/// step is essential for recursion: wildcard columns do not unfold the type.
/// https://pauillac.inria.fr/~maranget/papers/warn/warn004.html
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_coverage<'a>(
    ty: &Type,
    arms: impl IntoIterator<Item = (&'a TypedPattern, bool, Span)>,
    unifier: &mut Unifier,
    defs: &[TypeDef],
    span: Span,
    origin: OriginId,
    syms: &SymbolInterner,
    diags: &mut DiagnosticBag,
) {
    let mut matrix = Vec::new();
    let mut context = Context { unifier, defs, syms };
    // A scalar-only matrix has no fields to specialize. Its unguarded
    // constructors and wildcard can be tracked incrementally.
    let mut scalar = matches!(ty, Type::Unit | Type::Bool | Type::Char | Type::Int(_)
        | Type::BigInt | Type::Float(_) | Type::String).then(|| (HashSet::new(), false));
    for (pattern, guarded, arm_span) in arms {
        let row = [Some(pattern)];
        let useful = if let Some((seen, wildcard)) = &mut scalar {
            if *wildcard {
                false
            } else if let Some(ctor) = head(row[0]) {
                let key = ctor.key(ty);
                if guarded { !seen.contains(&key) } else { seen.insert(key) }
            } else {
                let useful = context.missing_head(ty, seen, false).is_some();
                *wildcard = useful && !guarded;
                useful
            }
        } else {
            context.useful(&matrix, &row, std::slice::from_ref(ty), false).is_some()
        };
        if !useful {
            diags.push(Diagnostic::warning("unreachable `match` arm: pattern already covered")
                .with_code("W0241").with_span(arm_span, "unreachable arm").with_origin(origin));
        } else if !guarded && scalar.is_none() {
            matrix.push(row.to_vec());
        }
    }
    let missing = match scalar {
        Some((seen, false)) => context.missing_head(ty, &seen, true),
        Some((_, true)) => None,
        None => context.useful(&matrix, &[None], std::slice::from_ref(ty), true)
            .and_then(|case| case.into_iter().next()),
    };
    if let Some(missing) = missing {
        diags.push(Diagnostic::error(format!("non-exhaustive `match`: missing case `{missing}`"))
            .with_code("E0240").with_span(span, "missing match arms").with_origin(origin));
    }
}

// None denotes an implicit wildcard (from specialization or omitted fields).
type Row<'a> = Vec<Option<&'a TypedPattern>>;

#[derive(Clone, Copy)]
enum Head<'a> {
    Literal(&'a MatchLiteral),
    Variant(u32),
    Record,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum HeadKey<'a> {
    Literal(MatchLiteralKey<'a>),
    Variant(u32),
    Record,
}

fn head<'a>(pattern: Option<&'a TypedPattern>) -> Option<Head<'a>> {
    match pattern {
        Some(TypedPattern::Literal(literal)) => Some(Head::Literal(literal)),
        Some(TypedPattern::Variant { tag, .. }) => Some(Head::Variant(*tag)),
        Some(TypedPattern::Record(_)) => Some(Head::Record),
        Some(TypedPattern::Bind(_) | TypedPattern::Wildcard) | None => None,
    }
}

impl<'a> Head<'a> {
    fn key(self, ty: &Type) -> HeadKey<'a> {
        match self {
            Self::Literal(literal) => HeadKey::Literal(literal.key(ty)),
            Self::Variant(tag) => HeadKey::Variant(tag),
            Self::Record => HeadKey::Record,
        }
    }
}

fn specialize<'a>(row: &[Option<&'a TypedPattern>], key: HeadKey<'_>, ty: &Type, arity: usize) -> Option<Row<'a>> {
    let first = row[0];
    let mut out = if let Some(p) = head(first) {
        if p.key(ty) != key {
            return None;
        }
        match first.expect("explicit constructor") {
            TypedPattern::Variant { fields, .. } => fields.iter().map(Some).collect(),
            TypedPattern::Record(fields) => {
                let mut out = vec![None; arity];
                for (index, pattern) in fields {
                    out[*index] = Some(pattern);
                }
                out
            }
            _ => Vec::new(),
        }
    } else {
        vec![None; arity]
    };
    out.extend_from_slice(&row[1..]);
    Some(out)
}

struct Context<'a> {
    unifier: &'a mut Unifier,
    defs: &'a [TypeDef],
    syms: &'a SymbolInterner,
}

impl Context<'_> {
    fn useful(
        &mut self,
        matrix: &[Row<'_>],
        query: &[Option<&TypedPattern>],
        types: &[Type],
        witness: bool,
    ) -> Option<Vec<String>> {
        if matrix.iter().any(|row| row.iter().all(|p| head(*p).is_none())) {
            return None;
        }
        let Some((first, tail)) = types.split_first() else {
            return Some(Vec::new());
        };
        let ty = self.unifier.resolve(first);
        if ty == Type::Never {
            return None;
        }
        if let Some(constructor) = head(query[0]) {
            return self.useful_case(matrix, query, &ty, tail, constructor, witness);
        }
        if let Type::Named { def, .. } = ty {
            if matches!(&self.defs[def.0 as usize].kind, TypeDefKind::Sum(sum) if sum.variants.is_empty()) {
                return None;
            }
        }

        let mut seen = HashSet::new();
        let signature = matrix.iter().filter_map(|row| head(row[0]))
            .filter(|h| seen.insert(h.key(&ty))).collect::<Vec<_>>();
        if let Some(missing) = self.missing_head(&ty, &seen, witness) {
            let default = matrix.iter().filter(|row| head(row[0]).is_none())
                .map(|row| row[1..].to_vec()).collect::<Vec<_>>();
            let mut rest = self.useful(&default, &query[1..], tail, witness)?;
            if witness {
                rest.insert(0, missing);
            }
            return Some(rest);
        }

        if tail.is_empty() && matches!(signature.first(), Some(Head::Literal(_))) {
            return None;
        }
        signature.into_iter().find_map(|constructor| {
            self.useful_case(matrix, query, &ty, tail, constructor, witness)
        })
    }

    fn useful_case(
        &mut self,
        matrix: &[Row<'_>],
        query: &[Option<&TypedPattern>],
        ty: &Type,
        tail: &[Type],
        constructor: Head<'_>,
        witness: bool,
    ) -> Option<Vec<String>> {
        let mut field_types = self.field_types(ty, constructor);
        let arity = field_types.len();
        field_types.extend_from_slice(tail);
        let key = constructor.key(ty);
        let rows = matrix.iter().filter_map(|row| specialize(row, key, ty, arity))
            .collect::<Vec<_>>();
        let query = specialize(query, key, ty, arity).expect("queried constructor");
        let mut rest = self.useful(&rows, &query, &field_types, witness)?;
        if witness {
            let case = self.format_head(ty, constructor, rest.drain(..arity));
            rest.insert(0, case);
        }
        Some(rest)
    }

    fn field_types(&self, ty: &Type, constructor: Head<'_>) -> Vec<Type> {
        match constructor {
            Head::Literal(_) => Vec::new(),
            Head::Variant(tag) => {
                let Type::Named { def, args } = ty else { unreachable!("typed variant") };
                let TypeDefKind::Sum(sum) = self.defs[def.0 as usize].kind.effective() else { unreachable!("typed variant") };
                sum.variants.iter().find(|v| v.tag == tag).unwrap().fields.iter()
                    .map(|field| Unifier::subst_generic(field, args)).collect()
            }
            Head::Record => {
                let Type::Named { def, args } = ty else { unreachable!("typed record") };
                let TypeDefKind::Record(record) = self.defs[def.0 as usize].kind.effective() else { unreachable!("typed record") };
                record.fields.iter().map(|field| Unifier::subst_generic(&field.ty, args)).collect()
            }
        }
    }

    /// Return a constructor (or representative of an open scalar signature)
    /// absent from the column. A wildcard is sufficient for an unconstrained
    /// scalar. Nominal witnesses retain their constructor and field names.
    fn missing_head(&self, ty: &Type, signature: &HashSet<HeadKey<'_>>, witness: bool) -> Option<String> {
        let missing_case = |ctor, arity| {
            if witness {
                self.format_head(ty, ctor, (0..arity).map(|_| "_".to_owned()))
            } else {
                String::new()
            }
        };
        let has = |ctor: Head<'_>| signature.contains(&ctor.key(ty));
        let text = |s: &str| if witness { s.to_owned() } else { String::new() };
        match ty {
            Type::Named { def, .. } => {
                let kind = &self.defs[def.0 as usize].kind;
                if matches!(kind, TypeDefKind::Opaque { .. }) && signature.is_empty() {
                    return Some(text("_"));
                }
                match kind.effective() {
                    TypeDefKind::Sum(sum) => {
                        let variant = sum.variants.iter().find(|v| !has(Head::Variant(v.tag)))?;
                        Some(missing_case(Head::Variant(variant.tag), variant.fields.len()))
                    }
                    TypeDefKind::Record(record) => (!has(Head::Record))
                        .then(|| missing_case(Head::Record, record.fields.len())),
                    TypeDefKind::Opaque { .. } => Some(text("_")),
                }
            }
            Type::Bool => [false, true].into_iter().find(|b| !has(Head::Literal(&MatchLiteral::Bool(*b))))
                .map(|b| text(if b { "true" } else { "false" })),
            Type::Unit => (!has(Head::Literal(&MatchLiteral::Unit))).then(|| text("()")),
            Type::Int(width) => {
                if signature.len() as u128 == 1u128 << width.bits() {
                    return None;
                }
                if !witness || signature.is_empty() {
                    return Some(text("_"));
                }
                let (positive, negative_start) = if width.is_signed() {
                    let max = (1u64 << (width.bits() - 1)) - 1;
                    (max, Some((-(max as i128) - 1) as u64))
                } else {
                    (u64::MAX >> (64 - width.bits()), None)
                };
                let missing = (0..=positive).chain(negative_start.into_iter().flat_map(|min| min..=u64::MAX))
                    .find(|&i| !signature.contains(&HeadKey::Literal(MatchLiteralKey::IntWord(i))))
                    .expect("incomplete integer signature");
                Some(if width.is_signed() { (missing as i64).to_string() } else { missing.to_string() })
            }
            Type::Char => {
                if signature.len() == 0x110000 - 0x800 {
                    return None;
                }
                if !witness || signature.is_empty() {
                    return Some(text("_"));
                }
                ('a'..='z').chain((0..=0x10ffff).filter_map(char::from_u32))
                    .map(MatchLiteral::Char).find(|c| !has(Head::Literal(c)))
                    .map(|c| format_literal(&c, ty))
            }
            _ if !witness || signature.is_empty() => Some(text("_")),
            Type::BigInt => (0..).map(|n| MatchLiteral::Int(BigInt::from_u64(n)))
                .find(|n| !has(Head::Literal(n))).map(|n| format_literal(&n, ty)),
            Type::Float(_) => (0..).map(|n| MatchLiteral::Float((n as f64).to_bits()))
                .find(|n| !has(Head::Literal(n))).map(|n| format_literal(&n, ty)),
            Type::String => std::iter::once(String::new()).chain((0..).map(|n| format!("missing{n}")))
                .map(|s| MatchLiteral::String(s.into())).find(|s| !has(Head::Literal(s)))
                .map(|s| format_literal(&s, ty)),
            _ => Some("_".into()),
        }
    }

    fn format_head(&self, ty: &Type, head: Head<'_>, fields: impl Iterator<Item = String>) -> String {
        match head {
            Head::Literal(lit) => format_literal(lit, ty),
            Head::Variant(tag) => {
                let Type::Named { def, .. } = ty else { unreachable!("typed variant") };
                let TypeDefKind::Sum(sum) = self.defs[def.0 as usize].kind.effective() else { unreachable!("typed variant") };
                let variant = sum.variants.iter().find(|v| v.tag == tag).unwrap();
                let name = self.syms.resolve(variant.name);
                let fields = fields.collect::<Vec<_>>().join(" ");
                if fields.is_empty() { name.to_owned() } else { format!("({name} {fields})") }
            }
            Head::Record => {
                let Type::Named { def, .. } = ty else { unreachable!("typed record") };
                let td = &self.defs[def.0 as usize];
                let TypeDefKind::Record(record) = td.kind.effective() else { unreachable!("typed record") };
                let mut out = format!("({}", self.syms.resolve(td.name));
                for (field, witness) in record.fields.iter().zip(fields) {
                    if witness != "_" {
                        use std::fmt::Write;
                        write!(out, " ({} {witness})", self.syms.resolve(field.name)).unwrap();
                    }
                }
                out.push(')');
                out
            }
        }
    }
}

fn format_literal(lit: &MatchLiteral, ty: &Type) -> String {
    match lit {
        MatchLiteral::Unit => "()".into(),
        MatchLiteral::Bool(b) => b.to_string(),
        MatchLiteral::Char(c) => match c {
            ' ' => "#\\space".into(),
            '\n' => "#\\newline".into(),
            '\t' => "#\\tab".into(),
            c => format!("#\\{c}"),
        },
        MatchLiteral::Int(n) if *ty == Type::BigInt => format!("{n}n"),
        MatchLiteral::Int(n) => n.to_string(),
        MatchLiteral::Float(bits) => format!("{:?}", f64::from_bits(*bits)),
        MatchLiteral::String(s) => format!("{s:?}"),
    }
}
