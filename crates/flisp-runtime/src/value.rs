use flisp_common::{BigInt, SymbolId, SymbolInterner};
use flisp_gc::{Heap, HeapRef, SharedBuffer};
use flisp_ir::{BindingId, TypeId};
use flisp_syntax::{Datum, Syntax};
use std::fmt;
use std::sync::Arc;

/// Typed element classification for packed buffers, slices, and zero-copy channels.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ElemKind {
    U8,
    I64,
    U64,
    F64,
    Ref,
    Any,
}

impl ElemKind {
    pub const fn stride(self) -> usize {
        match self {
            ElemKind::U8 => 1,
            ElemKind::I64 | ElemKind::U64 | ElemKind::F64 | ElemKind::Ref => 8,
            ElemKind::Any => 16,
        }
    }
}

/// Structured runtime errors raised by native traps, checked operations, continuations, and `eval`.
#[derive(Clone, Debug)]
pub enum RuntimeError {
    Arithmetic(String),
    BoundsOutOfRange { index: usize, len: usize },
    TypeMismatch { expected: String, found: String },
    UnboundName(String),
    BindingNotExposed(BindingId),
    InvalidSyntax(String),
    ExpiredDelimiter,
    ProtectedExtentCapture,
    CrossTaskContinuation,
    NonSendable(String),
    UserRaised(String),
    Cancelled,
    InactiveTaskScope,
    ChannelClosed,
    Io(String),
    Internal(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RuntimeError::Arithmetic(s) => write!(f, "ArithmeticError: {s}"),
            RuntimeError::BoundsOutOfRange { index, len } => {
                write!(f, "BoundsError: index {index} out of bounds for length {len}")
            }
            RuntimeError::TypeMismatch { expected, found } => {
                write!(f, "TypeError: expected `{expected}`, found `{found}`")
            }
            RuntimeError::UnboundName(s) => write!(f, "UnboundNameError: `{s}`"),
            RuntimeError::BindingNotExposed(b) => {
                write!(f, "EvalError: binding {b} is not exposed in supplied Environment")
            }
            RuntimeError::InvalidSyntax(s) => write!(f, "InvalidSyntaxError: {s}"),
            RuntimeError::ExpiredDelimiter => {
                write!(f, "ContinuationError: delimiter has expired")
            }
            RuntimeError::ProtectedExtentCapture => {
                write!(
                    f,
                    "ContinuationError: cannot capture continuation across protected resource extent"
                )
            }
            RuntimeError::CrossTaskContinuation => {
                write!(f, "ContinuationError: cannot invoke continuation across tasks")
            }
            RuntimeError::NonSendable(s) => {
                write!(f, "SendabilityError: `{s}` cannot be sent across isolates")
            }
            RuntimeError::UserRaised(msg) => write!(f, "Uncaught exception: {msg}"),
            RuntimeError::Cancelled => write!(f, "TaskCancelled"),
            RuntimeError::InactiveTaskScope => write!(f, "TaskScopeError: scope is not active in this task"),
            RuntimeError::ChannelClosed => write!(f, "ChannelClosedError"),
            RuntimeError::Io(s) => write!(f, "IoError: {s}"),
            RuntimeError::Internal(s) => write!(f, "InternalError: {s}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

/// High-level Rust view of a Flisp value for CLI/REPL display, host interop, and cross-isolate channels.
#[derive(Clone, Debug)]
pub enum Value {
    Unit,
    Bool(bool),
    Char(char),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    ISize(isize),
    USize(usize),
    F32(f32),
    F64(f64),
    BigInt(BigInt),
    Symbol(SymbolId),
    String(HeapRef),
    Datum(Datum),
    Syntax(Syntax),
    Buffer {
        obj: HeapRef,
        elem: ElemKind,
        len: usize,
    },
    Array {
        obj: HeapRef,
        len: u64,
    },
    FrozenBuffer {
        buf: Arc<SharedBuffer>,
        elem: ElemKind,
    },
    LocalFrozenBuffer {
        len: usize,
        elem: ElemKind,
    },
    Record {
        type_id: TypeId,
        obj: HeapRef,
        fields: Vec<Value>,
    },
    Variant {
        type_id: TypeId,
        tag: u32,
        obj: HeapRef,
        fields: Vec<Value>,
    },
    Cell(HeapRef),
    Closure(HeapRef),
    Continuation(HeapRef),
    Operative(u64),
    Environment(u64),
    Any(Box<Value>),
    RawWord(u64),
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Unit => "Unit",
            Value::Bool(_) => "Bool",
            Value::Char(_) => "Char",
            Value::I8(_) => "I8",
            Value::I16(_) => "I16",
            Value::I32(_) => "I32",
            Value::I64(_) => "I64",
            Value::U8(_) => "U8",
            Value::U16(_) => "U16",
            Value::U32(_) => "U32",
            Value::U64(_) => "U64",
            Value::ISize(_) => "ISize",
            Value::USize(_) => "USize",
            Value::F32(_) => "F32",
            Value::F64(_) => "F64",
            Value::BigInt(_) => "BigInt",
            Value::Symbol(_) => "Symbol",
            Value::String(_) => "String",
            Value::Datum(_) => "Datum",
            Value::Syntax(_) => "Syntax",
            Value::Buffer { .. } => "Buffer",
            Value::Array { .. } => "Array",
            Value::FrozenBuffer { .. } | Value::LocalFrozenBuffer { .. } => "FrozenBuffer",
            Value::Record { .. } => "Record",
            Value::Variant { .. } => "Variant",
            Value::Cell(_) => "Cell",
            Value::Closure(_) => "Fn",
            Value::Continuation(_) => "Continuation",
            Value::Operative(_) => "Operative",
            Value::Environment(_) => "Environment",
            Value::Any(_) => "Any",
            Value::RawWord(_) => "RawWord",
        }
    }

    pub fn heap_ref(&self) -> Option<HeapRef> {
        match self {
            Value::String(r)
            | Value::Cell(r)
            | Value::Closure(r)
            | Value::Continuation(r)
            | Value::Buffer { obj: r, .. }
            | Value::Array { obj: r, .. }
            | Value::Record { obj: r, .. }
            | Value::Variant { obj: r, .. } => Some(*r),
            Value::Any(inner) => inner.heap_ref(),
            _ => None,
        }
    }

    pub fn display(&self, heap: &Heap, syms: &SymbolInterner) -> String {
        match self {
            Value::Unit => "()".into(),
            Value::Bool(b) => b.to_string(),
            Value::Char(c) => format!("#\\{c}"),
            Value::I8(v) => v.to_string(),
            Value::I16(v) => v.to_string(),
            Value::I32(v) => v.to_string(),
            Value::I64(v) => v.to_string(),
            Value::U8(v) => v.to_string(),
            Value::U16(v) => v.to_string(),
            Value::U32(v) => v.to_string(),
            Value::U64(v) => v.to_string(),
            Value::ISize(v) => v.to_string(),
            Value::USize(v) => v.to_string(),
            Value::F32(v) => format!("{v}"),
            Value::F64(v) => format!("{v}"),
            Value::BigInt(b) => format!("{b}n"),
            Value::Symbol(s) => format!("'{}", syms.resolve(*s)),
            Value::String(r) => format!("{:?}", heap.read_string(*r)),
            Value::Datum(d) => format!("{d:?}"),
            Value::Syntax(_) => "#<syntax>".into(),
            Value::Buffer { len, elem, .. } => format!("#<buffer:{elem:?}[{len}]>"),
            Value::Array { len, .. } => format!("#<array[{len}]>"),
            Value::FrozenBuffer { buf, elem } => format!("#<frozen-buffer:{elem:?}[{}]>", buf.len),
            Value::LocalFrozenBuffer { len, elem } => format!("#<frozen-buffer:{elem:?}[{len}]>"),
            Value::Record { type_id, fields, .. } => {
                let fs: Vec<String> = fields.iter().map(|f| f.display(heap, syms)).collect();
                format!("#<record:{} ({})>", type_id.0, fs.join(" "))
            }
            Value::Variant { tag, fields, .. } => {
                let fs: Vec<String> = fields.iter().map(|f| f.display(heap, syms)).collect();
                format!("#<variant:{tag} ({})>", fs.join(" "))
            }
            Value::Cell(_) => "#<cell>".into(),
            Value::Closure(_) => "#<fn>".into(),
            Value::Continuation(_) => "#<continuation>".into(),
            Value::Operative(_) => "#<operative>".into(),
            Value::Environment(_) => "#<env>".into(),
            Value::Any(inner) => inner.display(heap, syms),
            Value::RawWord(w) => format!("{w}"),
        }
    }
}
