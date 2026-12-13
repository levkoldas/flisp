use crate::{BindingId, ProtocolId, Type, TypeDef, TypeFunctionDef, TypeId};
use flisp_common::{EffectSet, Fingerprint, SymbolId, TargetTriple};

/// Checked declarations shared between the front end and object lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceValue {
    pub ty: Type,
    pub effects: EffectSet,
    /// A callable stored in a global slot has no direct entry.
    pub entry: Option<ImportEntry>,
    /// True iff this binding may be referenced/called from a `spawn-isolate` thunk
    /// (for functions: top-level `defn` not transitively touching non-sendable globals;
    /// for values: `ty.is_sendable`).
    pub isolate_safe: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportEntry {
    pub params: Vec<Type>,
    pub ret: Type,
    pub effects: EffectSet,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportDeclaration {
    pub id: BindingId,
    pub name: SymbolId,
    pub signature: InterfaceValue,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceProtocolDef {
    pub identity: Fingerprint,
    pub name: SymbolId,
    pub type_param: SymbolId,
    /// `(method_name, method_fn_type)` where `Type::GenericParam(0)` stands for `type_param`.
    pub methods: Vec<(SymbolId, Type)>,
}

impl InterfaceProtocolDef {
    pub fn map_nominals(&mut self, map: &mut impl FnMut(TypeId) -> TypeId) {
        for (_, ty) in &mut self.methods {
            ty.map_nominals(map);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceProtocolMethodImpl {
    pub method_name: SymbolId,
    pub owner: SymbolId,
    pub symbol: SymbolId,
    pub signature: InterfaceValue,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceProtocolImpl {
    pub proto_id: ProtocolId,
    pub target_type: Type,
    pub methods: Vec<InterfaceProtocolMethodImpl>,
}

impl InterfaceProtocolImpl {
    pub fn map_nominals(&mut self, map: &mut impl FnMut(TypeId) -> TypeId) {
        self.target_type.map_nominals(map);
        for m in &mut self.methods {
            m.signature.ty.map_nominals(map);
            if let Some(entry) = &mut m.signature.entry {
                for p in &mut entry.params {
                    p.map_nominals(map);
                }
                entry.ret.map_nominals(map);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterfaceBinding {
    Value { owner: SymbolId, symbol: SymbolId, signature: InterfaceValue },
    Type(TypeId),
    TypeFunction(usize),
    RecordCtor(TypeId),
    FieldGet(TypeId, usize),
    FieldSet(TypeId, usize),
    VariantCtor { type_id: TypeId, tag: u32, arity: usize },
    Protocol(ProtocolId),
    ProtocolMethod { proto_id: ProtocolId, method_idx: usize },
}

impl InterfaceBinding {
    pub fn rebase_nominals(&mut self, ids: &[TypeId]) {
        self.map_nominals(&mut |id| ids[id.0 as usize]);
    }

    pub fn map_nominals(&mut self, map: &mut impl FnMut(TypeId) -> TypeId) {
        match self {
            Self::Value { signature, .. } => {
                signature.ty.map_nominals(map);
                if let Some(entry) = &mut signature.entry {
                    for p in &mut entry.params { p.map_nominals(map); }
                    entry.ret.map_nominals(map);
                }
            }
            Self::Type(id) | Self::RecordCtor(id) | Self::FieldGet(id, _) | Self::FieldSet(id, _)
            | Self::VariantCtor { type_id: id, .. } => *id = map(*id),
            Self::TypeFunction(_) | Self::Protocol(_) | Self::ProtocolMethod { .. } => {}
        }
    }
}

/// Front-end input separate from machine code. Type IDs index this artifact's
/// nominal table; declaration identities survive interning in another graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompilationInterface {
    pub module: SymbolId,
    pub target: TargetTriple,
    pub initialization_required: bool,
    pub concurrency_required: bool,
    pub types: Vec<TypeDef>,
    pub type_functions: Vec<TypeFunctionDef>,
    pub protocols: Vec<InterfaceProtocolDef>,
    pub protocol_impls: Vec<InterfaceProtocolImpl>,
    pub exports: Vec<(SymbolId, InterfaceBinding)>,
}

mod wire;
