use flisp_common::{BigInt, SymbolId, SymbolInterner};
use std::fmt::Write;
use std::sync::Arc;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum IntSuffix {
    None,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    ISize,
    USize,
    BigInt,
}

impl IntSuffix {
    pub fn as_str(self) -> &'static str {
        match self {
            IntSuffix::None => "",
            IntSuffix::I8 => "i8",
            IntSuffix::I16 => "i16",
            IntSuffix::I32 => "i32",
            IntSuffix::I64 => "i64",
            IntSuffix::U8 => "u8",
            IntSuffix::U16 => "u16",
            IntSuffix::U32 => "u32",
            IntSuffix::U64 => "u64",
            IntSuffix::ISize => "isize",
            IntSuffix::USize => "usize",
            IntSuffix::BigInt => "n",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum FloatSuffix {
    None,
    F32,
    F64,
}

impl FloatSuffix {
    pub fn as_str(self) -> &'static str {
        match self {
            FloatSuffix::None => "",
            FloatSuffix::F32 => "f32",
            FloatSuffix::F64 => "f64",
        }
    }
}

/// Ordinary Lisp data representation (`Datum`): symbols, literals, pairs, and empty list.
#[derive(Clone, Debug)]
pub enum Datum {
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
    Pair(Arc<Datum>, Arc<Datum>),
}

impl PartialEq for Datum {
    fn eq(&self, other: &Self) -> bool {
        let mut stack: Vec<(&Datum, &Datum)> = vec![(self, other)];
        while let Some((lhs, rhs)) = stack.pop() {
            if std::ptr::eq(lhs, rhs) {
                continue;
            }
            match (lhs, rhs) {
                (Datum::Nil, Datum::Nil) => {}
                (Datum::Bool(a), Datum::Bool(b)) if a == b => {}
                (Datum::Char(a), Datum::Char(b)) if a == b => {}
                (Datum::Int(a, sa), Datum::Int(b, sb)) if a == b && sa == sb => {}
                (Datum::Float(a, sa), Datum::Float(b, sb))
                    if a.to_bits() == b.to_bits() && sa == sb => {}
                (Datum::String(a), Datum::String(b)) if a == b => {}
                (Datum::Symbol(a), Datum::Symbol(b)) if a == b => {}
                (
                    Datum::QualifiedSymbol { module: m1, name: n1 },
                    Datum::QualifiedSymbol { module: m2, name: n2 },
                ) if m1 == m2 && n1 == n2 => {}
                (Datum::Pair(a1, d1), Datum::Pair(a2, d2)) => {
                    stack.push((d1, d2));
                    stack.push((a1, a2));
                }
                _ => return false,
            }
        }
        true
    }
}

impl Eq for Datum {}

impl std::hash::Hash for Datum {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let mut stack: Vec<&Datum> = vec![self];
        while let Some(d) = stack.pop() {
            match d {
                Datum::Nil => 0u8.hash(state),
                Datum::Bool(b) => {
                    1u8.hash(state);
                    b.hash(state);
                }
                Datum::Char(c) => {
                    2u8.hash(state);
                    c.hash(state);
                }
                Datum::Int(v, s) => {
                    3u8.hash(state);
                    v.hash(state);
                    s.hash(state);
                }
                Datum::Float(v, s) => {
                    4u8.hash(state);
                    v.to_bits().hash(state);
                    s.hash(state);
                }
                Datum::String(s) => {
                    5u8.hash(state);
                    s.hash(state);
                }
                Datum::Symbol(s) => {
                    6u8.hash(state);
                    s.hash(state);
                }
                Datum::QualifiedSymbol { module, name } => {
                    7u8.hash(state);
                    module.hash(state);
                    name.hash(state);
                }
                Datum::Pair(car, cdr) => {
                    8u8.hash(state);
                    stack.push(cdr);
                    stack.push(car);
                }
            }
        }
    }
}

impl Datum {
    pub fn list(items: impl IntoIterator<Item = Datum>) -> Datum {
        let vec: Vec<Datum> = items.into_iter().collect();
        let mut cur = Datum::Nil;
        for item in vec.into_iter().rev() {
            cur = Datum::Pair(Arc::new(item), Arc::new(cur));
        }
        cur
    }

    pub fn dotted_list(items: impl IntoIterator<Item = Datum>, tail: Datum) -> Datum {
        let vec: Vec<Datum> = items.into_iter().collect();
        let mut cur = tail;
        for item in vec.into_iter().rev() {
            cur = Datum::Pair(Arc::new(item), Arc::new(cur));
        }
        cur
    }

    pub fn to_vec(&self) -> Option<Vec<Datum>> {
        let mut out = Vec::new();
        let mut cur = self;
        loop {
            match cur {
                Datum::Nil => return Some(out),
                Datum::Pair(car, cdr) => {
                    out.push((**car).clone());
                    cur = cdr;
                }
                _ => return None,
            }
        }
    }

    pub fn print(&self, syms: &SymbolInterner) -> String {
        let mut buf = String::new();
        self.write_to(&mut buf, syms);
        buf
    }

    pub fn write_to(&self, out: &mut String, syms: &SymbolInterner) {
        match self {
            Datum::Nil => out.push_str("()"),
            Datum::Bool(true) => out.push_str("true"),
            Datum::Bool(false) => out.push_str("false"),
            Datum::Char(c) => match c {
                ' ' => out.push_str("#\\space"),
                '\n' => out.push_str("#\\newline"),
                '\t' => out.push_str("#\\tab"),
                '\r' => out.push_str("#\\return"),
                '\0' => out.push_str("#\\nul"),
                c if c.is_ascii_graphic() => {
                    out.push_str("#\\");
                    out.push(*c);
                }
                c => {
                    let _ = write!(out, "#\\u{{{:x}}}", *c as u32);
                }
            },
            Datum::Int(v, suf) => {
                out.push_str(&v.to_str_radix(10));
                out.push_str(suf.as_str());
            }
            Datum::Float(v, suf) => {
                if v.fract() == 0.0 && v.is_finite() {
                    let _ = write!(out, "{v:.1}");
                } else {
                    let _ = write!(out, "{v}");
                }
                out.push_str(suf.as_str());
            }
            Datum::String(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        '\0' => out.push_str("\\0"),
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Datum::Symbol(id) => out.push_str(syms.resolve(*id)),
            Datum::QualifiedSymbol { module, name } => {
                out.push_str(syms.resolve(*module));
                out.push_str("::");
                out.push_str(syms.resolve(*name));
            }
            Datum::Pair(_, _) => {
                out.push('(');
                let mut cur = self;
                let mut first = true;
                loop {
                    match cur {
                        Datum::Pair(car, cdr) => {
                            if !first {
                                out.push(' ');
                            }
                            first = false;
                            car.write_to(out, syms);
                            cur = cdr;
                        }
                        Datum::Nil => break,
                        other => {
                            out.push_str(" . ");
                            other.write_to(out, syms);
                            break;
                        }
                    }
                }
                out.push(')');
            }
        }
    }
}
