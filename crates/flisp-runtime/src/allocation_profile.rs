use flisp_common::{Origin, OriginId, OriginTable, SourceMap, Span, SymbolInterner};
use flisp_gc::Heap;
use flisp_ir::{DescId, InstOp, Intrinsic, SsaConst, SsaModule, TypeDef};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct AllocationSite {
    pub file: String,
    pub line: u32,
    pub column: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AllocationProfileRow {
    pub site: Option<AllocationSite>,
    pub type_name: String,
    pub allocations: u64,
    pub bytes: u64,
}

#[derive(Clone, Default)]
pub(super) struct SourceProvenance {
    pub(super) sources: SourceMap,
    pub(super) origins: OriginTable,
    // Tokens are local to this isolate and never overlap between compiled modules.
    sites: HashMap<OriginId, Option<String>>,
    reflective_sites: HashMap<OriginId, OriginId>,
}

impl SourceProvenance {
    pub(super) fn reflective_site(&mut self, origin: OriginId) -> OriginId {
        if origin == OriginId::DUMMY {
            return origin;
        }
        *self.reflective_sites.entry(origin).or_insert_with(|| {
            let site = self.origins.alias(origin);
            self.sites.insert(site, None);
            site
        })
    }

    /// Replace emission-only SSA origins with runtime allocation tokens. Keep
    /// syntax constants' origins intact for subsequent reflective compilation.
    pub(super) fn register(&mut self, ssa: &mut SsaModule, syms: &SymbolInterner, defs: &[TypeDef]) {
        for inst in ssa.functions.iter_mut().flat_map(|f| &mut f.blocks).flat_map(|b| &mut b.insts) {
            let typed = match &inst.op {
                InstOp::AllocRecord { .. }
                | InstOp::AllocSum { .. }
                | InstOp::TryCast { .. }
                | InstOp::Box { .. }
                | InstOp::MakeVau { .. }
                | InstOp::Intrinsic { op: Intrinsic::CellNew | Intrinsic::BufNew | Intrinsic::BufNewZeroed, .. } => true,
                InstOp::MakeClosure { .. }
                | InstOp::CallCC { .. }
                | InstOp::Const(SsaConst::String(_) | SsaConst::FuncRef(_))
                | InstOp::Intrinsic { .. } => false,
                _ => continue,
            };
            inst.origin = if inst.origin == OriginId::DUMMY && !typed {
                OriginId::DUMMY
            } else {
                let site = self.origins.alias(inst.origin);
                self.sites.insert(site, typed.then(|| inst.ty.format(syms, defs)));
                site
            };
        }
    }

    // Attribute macro-introduced allocations to the outer use site, not to a
    // call within the implementation of the macro. An unexpanded operand's
    // original source origin still identifies that operand directly.
    fn source_span(&self, mut origin: OriginId) -> Span {
        let mut span = Span::DUMMY;
        for _ in 0..128 {
            match self.origins.get(origin) {
                Origin::Source(source) => return if span.is_dummy() { source } else { span },
                Origin::Expanded { call_site, parent, .. } => {
                    if !call_site.is_dummy() {
                        span = call_site;
                    }
                    origin = parent;
                }
            }
        }
        span
    }

    pub(super) fn location(&self, span: Span) -> Option<AllocationSite> {
        let file = self.sources.get(span.file)?;
        if !file.src.is_char_boundary(span.start as usize) {
            return None;
        }
        let position = file.line_col(span.start);
        Some(AllocationSite { file: file.name.clone(), line: position.line, column: position.col })
    }

    pub(super) fn report(&self, heap: &Heap) -> Vec<AllocationProfileRow> {
        let mut rows = BTreeMap::<(Option<AllocationSite>, &str), (u64, u64)>::new();
        let mut unattributed = heap.stats.by_type.clone();
        for (&(origin, desc), &(allocations, bytes)) in &heap.stats.by_origin_and_type {
            let Some(type_name) = self.sites.get(&origin) else {
                continue;
            };
            let site = self.location(self.source_span(origin));
            let name = type_name.as_deref().unwrap_or(&heap.descriptor(desc).name);
            let row = rows.entry((site, name)).or_default();
            row.0 += allocations;
            row.1 += bytes;
            let descriptor_total = &mut unattributed[desc.0 as usize];
            descriptor_total.0 -= allocations;
            descriptor_total.1 -= bytes;
        }
        for (desc, (allocations, bytes)) in unattributed.into_iter().enumerate() {
            if allocations != 0 {
                let row = rows.entry((None, &heap.descriptor(DescId(desc as u32)).name)).or_default();
                row.0 += allocations;
                row.1 += bytes;
            }
        }
        rows.into_iter().map(|((site, type_name), (allocations, bytes))| AllocationProfileRow {
            site, type_name: type_name.into(), allocations, bytes,
        }).collect()
    }
}
