use super::{I32, Result, Type, WasmType, uleb, vector_section};
use flisp_common::Fingerprint;
use std::collections::HashMap;
use std::ops::Range;

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub(super) struct Field {
    pub ty: WasmType,
    pub mutable: bool,
    pub nullable: bool,
}

#[derive(Clone, Eq, PartialEq, Hash)]
pub(super) struct NominalType {
    pub identity: Fingerprint,
    pub contract: Fingerprint,
    pub fields: Vec<Field>,
}

#[derive(Clone, Eq, PartialEq, Hash)]
pub(super) enum Composite {
    Function { params: Vec<WasmType>, result: Option<WasmType> },
    Array(WasmType),
    View(usize),
    Cell(Option<WasmType>),
    Callable(usize),
    Closure { parent: usize, signature: usize, captures: Vec<Field> },
    AnyBox,
    /// Arbitrary-precision signed integer: `(struct (field i32) (field (ref $ArrU32)))`
    BigInt(usize),
    // Wasm compares the representation structurally, whereas a package must
    // also agree about which Flisp declaration and typed fields it is using.
    Nominal(Box<NominalType>),
}

impl Composite {
    pub(super) fn child(&self, i: usize) -> Option<WasmType> {
        match self {
            Self::Function { params, result } => {
                if i == params.len() { *result } else { params.get(i).copied() }
            }
            Self::Array(field) if i == 0 => Some(*field),
            Self::Cell(field) if i == 0 => *field,
            Self::View(owner) if i == 0 => Some(WasmType::Ref(*owner)),
            Self::BigInt(limbs) if i == 0 => Some(WasmType::Ref(*limbs)),
            Self::Callable(signature) if i == 0 => Some(WasmType::Ref(*signature)),
            Self::Closure { parent, signature, captures } => match i {
                0 => Some(WasmType::Ref(*parent)),
                1 => Some(WasmType::Ref(*signature)),
                _ => captures.get(i - 2).map(|field| field.ty),
            },
            Self::Nominal(ty) => ty.fields.get(i).map(|field| field.ty),
            _ => None,
        }
    }

    pub(super) fn remap(mut self, index: impl Fn(usize) -> usize) -> Self {
        let remap = |ty: &mut WasmType| {
            if let WasmType::Ref(id) | WasmType::NullableRef(id) = ty { *id = index(*id); }
        };
        match &mut self {
            Self::Function { params, result } => {
                params.iter_mut().for_each(remap);
                if let Some(result) = result { remap(result); }
            }
            Self::Array(field) | Self::Cell(Some(field)) => remap(field),
            Self::View(owner) => *owner = index(*owner),
            Self::BigInt(limbs) => *limbs = index(*limbs),
            Self::Callable(signature) => *signature = index(*signature),
            Self::Closure { parent, signature, captures } => {
                *parent = index(*parent);
                *signature = index(*signature);
                captures.iter_mut().for_each(|field| remap(&mut field.ty));
            }
            Self::Cell(None) | Self::AnyBox => {}
            Self::Nominal(ty) => ty.fields.iter_mut().for_each(|field| remap(&mut field.ty)),
        }
        self
    }

    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Self::Function { params, result } => {
                out.push(0x60);
                uleb(out, params.len());
                for &param in params { param.encode(out, false); }
                uleb(out, usize::from(result.is_some()));
                if let Some(result) = result { result.encode(out, false); }
            }
            Self::Array(field) => {
                out.push(0x5e);
                // Reference buffers can start zeroed.
                field.encode(out, true);
                out.push(1);
            }
            Self::View(owner) => {
                // A slice retains a packed array and an immutable window;
                // subslicing never copies elements.
                // https://srfi.schemers.org/srfi-231/srfi-231.html
                out.extend([0x5f, 3]);
                WasmType::Ref(*owner).encode(out, false);
                out.extend([0, I32, 0, I32, 0]);
            }
            Self::Cell(field) => {
                out.push(0x5f);
                uleb(out, usize::from(field.is_some()));
                if let Some(field) = field {
                    field.encode(out, true);
                    out.push(1);
                }
            }
            Self::Callable(signature) => {
                out.extend([0x50, 0, 0x5f, 1]); // non-final subtype, no parent, one struct field
                write_code_field(out, *signature);
            }
            Self::Closure { parent, signature, captures } => {
                out.extend([0x4f, 1]); // final subtype with a single parent
                uleb(out, *parent);
                out.push(0x5f);
                uleb(out, 1 + captures.len());
                write_code_field(out, *signature);
                write_fields(out, captures);
            }
            // Immutable dynamic type word, scalar bits, nullable GC payload, and type name string.
            Self::AnyBox => out.extend([0x5f, 4, super::I64, 0, super::I64, 0, super::EQREF, 0, super::EQREF, 0]),
            Self::BigInt(limbs) => {
                out.extend([0x5f, 2, I32, 0]);
                WasmType::Ref(*limbs).encode(out, false);
                out.push(0);
            }
            Self::Nominal(ty) => {
                out.push(0x5f);
                uleb(out, ty.fields.len());
                write_fields(out, &ty.fields);
            }
        }
    }
}

fn write_code_field(out: &mut Vec<u8>, signature: usize) {
    WasmType::Ref(signature).encode(out, false);
    out.push(0); // immutable, including in every closure subtype
}

fn write_fields(out: &mut Vec<u8>, fields: &[Field]) {
    for field in fields {
        field.ty.encode(out, field.nullable);
        out.push(u8::from(field.mutable));
    }
}

// The graph stores type indices, not recursive-group indices. Every index in
// a group is visible in every member, but no member can refer to a later group.
// https://webassembly.github.io/gc/core/binary/types.html#recursive-types
pub(super) struct TypeGraph {
    pub slots: Vec<Option<Composite>>,
    pub groups: Vec<Range<usize>>,
}

impl TypeGraph {
    pub(super) fn write(self, out: &mut Vec<u8>) {
        let mut declarations = Vec::new();
        for group in &self.groups {
            if group.len() > 1 {
                declarations.push(0x4e);
                uleb(&mut declarations, group.len());
            }
            // The implicit one-member group also permits a self reference.
            for id in group.clone() { self.slots[id].as_ref().unwrap().write(&mut declarations); }
        }
        vector_section(out, 1, self.groups.len(), &declarations);
    }

    // Consume one dependency-ordered group, translating exterior references
    // through the indices of already consumed groups.
    pub(super) fn intern_group(&mut self, group: usize, indices: &mut [usize], table: &mut TypeTable) {
        let range = self.groups[group].clone();
        let first = range.start;
        let map = |id| if range.contains(&id) { group_ref(id - first) } else { indices[id] };
        let start = if range.len() == 1 {
            table.intern_one(self.slots[first].take().unwrap().remap(map))
        } else {
            let members = self.slots[range.clone()].iter_mut().map(|ty| ty.take().unwrap().remap(map)).collect();
            table.intern_rec(members, |_, _| {})
        };
        for (i, id) in range.enumerate() { indices[id] = start + i; }
    }
}

// Interior references are normalized to group-relative ordinals in interner
// keys. Real indices are bounded by the size of the in-memory type table.
// Closed recursive types compare by group and member, not by a recursively
// hashed unrolling of their fields.
// https://webassembly.github.io/gc/core/valid/matching.html#defined-types
fn group_ref(member: usize) -> usize { usize::MAX - member }
fn is_group_ref(id: usize) -> bool { id > isize::MAX as usize }
pub(super) fn absolute(id: usize, group_start: usize) -> usize {
    if is_group_ref(id) { group_start + (usize::MAX - id) } else { id }
}

#[derive(Default)]
pub(super) struct TypeTable {
    pub ids: HashMap<Composite, usize>,
    recursive: HashMap<Vec<Composite>, usize>,
    groups: Vec<Range<usize>>,
    pub count: usize,
}

impl TypeTable {
    pub(super) fn intern(&mut self, ty: Composite) -> usize {
        *self.ids.entry(ty).or_insert_with(|| {
            let first = self.count;
            self.count += 1;
            self.groups.push(first..self.count);
            first
        })
    }

    fn intern_one(&mut self, ty: Composite) -> usize {
        if (0..).map_while(|i| ty.child(i)).any(|child| matches!(child, WasmType::Ref(id) | WasmType::NullableRef(id) if is_group_ref(id))) {
            self.intern_rec(vec![ty], |_, _| {})
        } else {
            self.intern(ty)
        }
    }

    fn intern_rec(&mut self, members: Vec<Composite>, added: impl FnOnce(&[Composite], usize)) -> usize {
        *self.recursive.entry(members).or_insert_with_key(|members| {
            let first = self.count;
            self.count += members.len();
            self.groups.push(first..self.count);
            added(members, first);
            first
        })
    }

    pub(super) fn function_shapes(&self) -> Vec<Option<(&[WasmType], Option<WasmType>, usize)>> {
        let mut shapes = vec![None; self.count];
        let singleton = self.ids.iter().map(|(ty, &id)| (id, id, ty));
        let recursive = self.recursive.iter().flat_map(|(members, &start)| {
            members.iter().enumerate().map(move |(i, ty)| (start + i, start, ty))
        });
        for (id, start, ty) in singleton.chain(recursive) {
            if let Composite::Function { params, result } = ty {
                shapes[id] = Some((params.as_slice(), *result, start));
            }
        }
        shapes
    }

    pub(super) fn into_graph(self) -> TypeGraph {
        let mut slots = Vec::with_capacity(self.count);
        slots.resize_with(self.count, || None);
        for (ty, i) in self.ids { slots[i] = Some(ty); }
        for (members, first) in self.recursive {
            for (i, ty) in members.into_iter().enumerate() {
                slots[first + i] = Some(ty.remap(|id| absolute(id, first)));
            }
        }
        TypeGraph { slots, groups: self.groups }
    }

    // Iterative Tarjan traversal of the pending type graph. Components are
    // completed in dependency order, and only members of a genuine cycle need
    // to share a Wasm rec group. https://doi.org/10.1137/0201010
    pub(super) fn intern_pending(
        &mut self, pending: &mut [Option<Composite>], aliases: &mut HashMap<Composite, usize>,
    ) -> Vec<usize> {
        struct Node {
            low: usize,
            discovery: usize,
            index: usize,
            group: usize,
        }
        let base = self.count;
        let mut nodes = Vec::with_capacity(pending.len());
        nodes.resize_with(pending.len(), || Node { low: usize::MAX, discovery: usize::MAX, index: usize::MAX, group: usize::MAX });
        let mut seen = 0;
        let mut stack = Vec::new();
        let mut frames = Vec::<(usize, usize)>::new();
        let mut order = Vec::new();
        for root in 0..pending.len() {
            if nodes[root].discovery != usize::MAX { continue; }
            frames.push((root, 0));
            while let Some((i, field)) = frames.last_mut() {
                let i = *i;
                if nodes[i].discovery == usize::MAX {
                    nodes[i].discovery = seen;
                    nodes[i].low = seen;
                    seen += 1;
                    stack.push(i);
                }
                let ty = pending[i].as_ref().unwrap();
                if let Some(child) = ty.child(*field) {
                    *field += 1;
                    if let WasmType::Ref(id) | WasmType::NullableRef(id) = child && id >= base {
                        let child = id - base;
                        if nodes[child].discovery == usize::MAX {
                            frames.push((child, 0));
                        } else if nodes[child].index == usize::MAX {
                            nodes[i].low = nodes[i].low.min(nodes[child].discovery);
                        }
                    }
                    continue;
                }
                frames.pop();
                if let Some(&(parent, _)) = frames.last() {
                    nodes[parent].low = nodes[parent].low.min(nodes[i].low);
                }
                if nodes[i].low != nodes[i].discovery { continue; }
                let first = stack.iter().rposition(|&member| member == i).unwrap();
                let group = &stack[first..];
                let remap = |id: usize, nodes: &[Node]| {
                    if id < base { id } else {
                        let node = &nodes[id - base];
                        if node.index != usize::MAX { node.index } else { group_ref(node.group) }
                    }
                };
                if group.len() == 1 {
                    nodes[i].group = 0;
                    let ty = pending[i].take().unwrap().remap(|id| remap(id, &nodes));
                    nodes[i].index = self.intern_one(ty);
                } else {
                    // All cycles include a nominal declaration. Order the
                    // group from its least stable identity by field-order
                    // traversal, independent of discovery order and local IDs.
                    let anchor = group.iter().filter_map(|&member| {
                        if let Composite::Nominal(ty) = pending[member].as_ref().unwrap() {
                            Some((ty.identity, member))
                        } else { None }
                    }).min().expect("recursive layout has a nominal declaration").1;
                    for &member in group { nodes[member].group = usize::MAX - 1; }
                    order.clear();
                    order.push(anchor);
                    nodes[anchor].group = 0;
                    let mut next = 0;
                    while next < order.len() {
                        let ty = pending[order[next]].as_ref().unwrap();
                        next += 1;
                        for child in (0..).map_while(|field| ty.child(field)) {
                            if let WasmType::Ref(id) | WasmType::NullableRef(id) = child && id >= base {
                                let child = id - base;
                                if nodes[child].group == usize::MAX - 1 {
                                    nodes[child].group = order.len();
                                    order.push(child);
                                }
                            }
                        }
                    }
                    debug_assert_eq!(order.len(), group.len());
                    let members = order.iter().map(|&i| pending[i].take().unwrap().remap(|id| remap(id, &nodes))).collect();
                    let start = self.intern_rec(members, |members, start| {
                        // A container in the group is also usable on its own.
                        // Reuse the exact member, not a structurally different
                        // singleton whose child happens to be a group member.
                        for (i, ty) in members.iter().enumerate() {
                            if !matches!(ty, Composite::Nominal(_)) {
                                aliases.insert(ty.clone().remap(|id| absolute(id, start)), start + i);
                            }
                        }
                    });
                    for (i, &member) in order.iter().enumerate() { nodes[member].index = start + i; }
                }
                stack.truncate(first);
            }
        }
        nodes.into_iter().map(|node| node.index).collect()
    }
}

pub(super) fn named(ty: &Type) -> Result<flisp_ir::TypeId> {
    match ty {
        Type::Named { def, args } if args.is_empty() => Ok(*def),
        _ => Err(format!("expected a concrete nominal Wasm type, got {ty:?}")),
    }
}
