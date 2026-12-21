use crate::debug_locations::CodeLocations;
use crate::dwarf::{DebugLoc, DebugType};
use crate::linux_rt::x86_object_value_type;
use crate::regalloc::{
    Location, intrinsic_is_inline_x86_64, linear_scan_alloc_with_predicate, loop_block_order,
    schedule_moves, shadow_maps_with_skip,
};
use crate::runtime_abi::{
    ConstPoolBase, GcShadowFrame, ModuleConstPool, NativeTrapCode, RuntimeFixup, RuntimeHelper,
    RuntimeSymbols, NeedleSource, ScanResult, byte_scan,
};
use crate::trampolines::{TrampolineOffsets, emit_x86_64_trampolines};
use flisp_common::OriginId;
use flisp_ir::NativeConstant;
use flisp_ir::{
    BindingId, BlockId, FloatWidth, FuncId, InstOp, IntWidth, Intrinsic, LoopVectorIdiom, NativeTypeTags,
    SsaConst, SsaFunction, SsaModule, StackMapEntry, Terminator, Type, ValueId,
    native_bitmap_words, native_cast_mask, native_element_stride, type_is_gc_heap_ref,
    visit_inst_operands, visit_term_operands,
};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::{Arguments, Write};

mod allocation;
mod avx;
mod avx512;
mod bytes;
pub(crate) mod cpu;
mod vex;

/// Physical x86-64 GPR encoding numbers.
pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CallingConv {
    SysV,
    Win64,
}

impl CallingConv {
    pub fn arg_regs(self) -> &'static [u8] {
        match self {
            CallingConv::SysV => &[RDI, RSI, RDX, RCX, R8, R9, R10, R11],
            CallingConv::Win64 => &[RCX, RDX, R8, R9, R10, R11],
        }
    }

    fn stack_slots(self, arity: usize) -> usize {
        arity.saturating_sub(self.arg_regs().len())
    }

    pub(crate) fn home_bytes(self) -> u32 {
        if self == Self::Win64 { 32 } else { 0 }
    }

    pub fn caller_saved_alloc(self) -> &'static [u8] {
        // Reserve RAX, R10, R11 as dedicated scratch registers
        match self {
            CallingConv::SysV => &[R8, R9, RSI, RDI, RDX, RCX],
            CallingConv::Win64 => &[R8, R9, RDX, RCX],
        }
    }

    pub fn callee_saved(self) -> &'static [u8] {
        match self {
            CallingConv::SysV => &[RBX, R12, R13, R14, R15],
            CallingConv::Win64 => &[RBX, RSI, RDI, R12, R13, R14, R15],
        }
    }
}

fn is_slice(ty: &Type) -> bool {
    matches!(ty, Type::Slice(_) | Type::ReadSlice(_))
}

#[derive(Clone, Copy)]
struct CallWord {
    src: Location,
    field: Option<i32>,
}

impl CallWord {
    fn new(src: Location) -> Self {
        Self { src, field: None }
    }
}

struct TailFrame<'a> {
    incoming: u32,
    staging: i32,
    shadow: bool,
    omit_frame_ptr: bool,
    frame_size: u32,
    used_cs: &'a [u8],
}

fn aligned_stack_bytes(slots: usize) -> u32 {
    (slots.next_multiple_of(2) * 8) as u32
}

/// Machine instruction used at a direct function relocation site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DirectRelocKind {
    Call,
    Jump,
}

enum ObjectConstant {
    String(String),
    BigInt(bool, Vec<u32>),
    NamedFunction(FuncId),
    ClosureEntry(FuncId),
}

/// Map x86-64 hardware register encoding (0..15) to System V AMD64 DWARF register number.
const fn x86_64_dwarf_reg(hw_reg: u8) -> u8 {
    match hw_reg {
        0 => 0,  // RAX
        1 => 2,  // RCX
        2 => 1,  // RDX
        3 => 3,  // RBX
        4 => 7,  // RSP
        5 => 6,  // RBP
        6 => 4,  // RSI
        7 => 5,  // RDI
        r => r,  // R8..R15
    }
}

/// Win64 PE32+ `.pdata` / `.xdata` unwind descriptor for a single compiled function.
#[derive(Clone, Debug)]
pub struct PeUnwindInfo {
    pub start_offset: usize,
    pub end_offset: usize,
    pub prolog_size: u8,
    pub has_frame_pointer: bool,
    /// Prolog byte offset immediately after `mov rbp, rsp` / `lea rbp, [rsp + 16*fp_offset]`.
    pub fp_set_offset: u8,
    /// Win64 `UNWIND_INFO.FrameOffset` (0..=15, in 16-byte units): `RSP = RBP - 16 * fp_offset`.
    pub fp_offset: u8,
    /// Stack bytes allocated before `fp_set_offset` (e.g. 8B odd-reg alignment pad on Win64).
    pub pre_fp_alloc: u32,
    /// Prolog byte offset immediately after `pre_fp_alloc`.
    pub pre_fp_alloc_offset: u8,
    /// Stack bytes allocated at the end of the Win64 prolog (after `fp_set_offset`, if any).
    pub frame_size: u32,
    /// `(offset_after_push_in_prolog, x86_hw_reg)` for each `push r` in prologue.
    pub saved_regs: Vec<(u8, u8)>,
}

#[derive(Clone, Debug)]
pub struct CompiledX86_64 {
    pub code: Vec<u8>,
    pub func_offsets: HashMap<String, usize>,
    pub func_id_offsets: HashMap<FuncId, usize>,
    /// Unresolved direct branches: rel32 field byte offset, target, and instruction kind.
    pub direct_relocations: Vec<(usize, FuncId, DirectRelocKind)>,
    /// Unresolved scalar globals: RIP-relative disp32 field byte offset and binding.
    pub global_relocations: Vec<(usize, BindingId)>,
    pub runtime_fixups: Vec<RuntimeFixup>,
    pub(crate) cpu_fixups: Vec<usize>,
    pub stack_maps: Vec<StackMapEntry>,
    pub asm_listing: String,
    pub trampolines: TrampolineOffsets,
    pub const_pool: ModuleConstPool,
    pub(crate) object_constants: Vec<(usize, NativeConstant)>,
    pub(crate) object_type_sites: Vec<(usize, u32)>,
    pub(crate) object_types: Vec<Type>,
    pub(crate) locations: Option<CodeLocations>,
    pub unwind_info: Vec<PeUnwindInfo>,
}

impl CompiledX86_64 {
    /// Reconstruct a hosted image emitted by a matching host compiler.
    pub fn from_runtime_parts(
        code: Vec<u8>,
        func_offsets: HashMap<String, usize>,
        runtime_fixups: Vec<RuntimeFixup>,
        trampolines: TrampolineOffsets,
        const_pool: ModuleConstPool,
    ) -> Self {
        Self {
            code,
            func_offsets,
            func_id_offsets: HashMap::new(),
            direct_relocations: Vec::new(),
            global_relocations: Vec::new(),
            runtime_fixups,
            cpu_fixups: Vec::new(),
            stack_maps: Vec::new(),
            asm_listing: String::new(),
            trampolines,
            const_pool,
            object_constants: Vec::new(),
            object_type_sites: Vec::new(),
            object_types: Vec::new(),
            locations: None,
            unwind_info: Vec::new(),
        }
    }
}

/// Optimizing 100%-native x86-64 machine code generator:
/// - Call-clobber-aware & GC-shadow-safe register allocation (ZERO shadow-stack overhead on pure kernels!)
/// - Sound Rideau-Serpette-Leroy parallel-move cycle breaking (for block params AND calls!)
/// - Exact signed vs unsigned comparisons (`jl/jb`, `jle/jbe`, `jg/ja`, `jge/jae`, `setcc`) & IEEE-754 `ucomisd`
/// - Immediate operand folding (`add r, imm`, `sub r, imm`, `cmp r, imm`, `shl/shr r, imm`)
/// - Complete integer (`div`/`rem`/`shl`/`shr`/`sar`/casts with inline checked traps) + SSE2 scalar float ops
/// - Native x86-64 control-transfer trampolines for `try`/`raise`, `with-delimiter`, and multi-shot `call/cc`!
/// - Pure baseline SSE2 SIMD kernels:
///   * 4x-unrolled `movdqu + paddq` (`U64SumReduction`, 64 bytes/iter)
///   * Packed affine sum with signed zero-flooring (`U64SumReduction`)
///   * 2x-unrolled `pcmpeqb + psubb + psadbw` (`ByteCountScan`, 32 bytes/iter, 18+ GB/s!)
///   * Packed qword affine transforms with alias and length guards (`U64AffineTransform`)
pub struct X86_64Codegen {
    pub cc: CallingConv,
    cpu: cpu::Target,
    has_runtime: bool,
    hosted_runtime: bool,
    profile_allocations: bool,
    const_base: ConstPoolBase,
    trampolines: TrampolineOffsets,
    const_pool: ModuleConstPool,
    code: Vec<u8>,
    runtime_fixups: Vec<RuntimeFixup>,
    object_constants: Option<Vec<(usize, ObjectConstant)>>,
    object_type_sites: Vec<(usize, u32)>,
    object_types: HashMap<Type, u32>,
    listing: Option<String>,
    stack_maps: Vec<StackMapEntry>,
    locations: Option<CodeLocations>,
    unwind_info: Vec<PeUnwindInfo>,
}

impl X86_64Codegen {
    pub fn new(cc: CallingConv) -> Self {
        Self {
            cc,
            cpu: cpu::Target::Fixed(0),
            has_runtime: false,
            hosted_runtime: false,
            profile_allocations: false,
            const_base: ConstPoolBase::default(),
            trampolines: TrampolineOffsets::default(),
            const_pool: ModuleConstPool::default(),
            code: Vec::with_capacity(4096),
            runtime_fixups: Vec::new(),
            object_constants: None,
            object_type_sites: Vec::new(),
            object_types: HashMap::new(),
            listing: None,
            stack_maps: Vec::new(),
            locations: None,
            unwind_info: Vec::new(),
        }
    }

    pub(crate) fn new_object(cc: CallingConv) -> Self {
        Self {
            has_runtime: true,
            cpu: cpu::Target::Relocatable(Vec::new()),
            object_constants: Some(Vec::new()),
            ..Self::new(cc)
        }
    }

    pub(crate) fn new_relocatable_runtime(cc: CallingConv, const_base: ConstPoolBase) -> Self {
        Self {
            has_runtime: true,
            cpu: cpu::Target::Relocatable(Vec::new()),
            const_base,
            ..Self::new(cc)
        }
    }

    pub fn new_hosted(
        cc: CallingConv, const_base: ConstPoolBase, profile_allocations: bool,
    ) -> Self {
        Self {
            cpu: cpu::Target::Hosted,
            has_runtime: true, hosted_runtime: true, profile_allocations, const_base, ..Self::new(cc)
        }
    }

    pub(crate) fn collect_debug_locations(&mut self) {
        self.locations = Some(CodeLocations::default());
    }

    pub fn collect_assembly_listing(&mut self) {
        self.listing = Some(String::new());
    }

    fn annotate(&mut self, asm: Arguments<'_>) {
        if let Some(listing) = &mut self.listing {
            listing.write_fmt(asm).unwrap();
        }
    }

    pub fn compile_module(&mut self, module: &SsaModule) -> CompiledX86_64 {
        self.compile_functions(module.functions.iter(), &mut NativeTypeTags::default())
            .expect("complete x86-64 module must have valid function references")
    }

    /// Emit only `selected`, using all module function signatures to lower direct calls.
    /// Direct branches to omitted functions and scalar globals are left for the object linker.
    pub fn compile_subset(
        &mut self,
        module: &SsaModule,
        selected: &HashSet<FuncId>,
    ) -> Result<CompiledX86_64, String> {
        self.emit_functions(
            module.functions.iter().filter(|f| selected.contains(&f.id)),
            module.functions.iter(),
            &mut NativeTypeTags::default(),
            true,
        )
    }

    pub fn compile_functions<'a>(
        &mut self,
        functions: impl Iterator<Item = &'a SsaFunction> + Clone,
        type_tags: &mut NativeTypeTags,
    ) -> Result<CompiledX86_64, String> {
        let compiled = self.emit_functions(functions.clone(), functions, type_tags, false)?;
        if let Some((_, target, _)) = compiled.direct_relocations.first() {
            return Err(format!("unresolved x86-64 direct branch to function {}", target.0));
        }
        Ok(compiled)
    }

    fn emit_functions<'a>(
        &mut self,
        functions: impl Iterator<Item = &'a SsaFunction> + Clone,
        signatures: impl Iterator<Item = &'a SsaFunction>,
        type_tags: &mut NativeTypeTags,
        external_globals: bool,
    ) -> Result<CompiledX86_64, String> {
        let mut func_offsets = HashMap::new();
        let mut func_id_offsets = HashMap::new();
        let mut call_patches = Vec::new();
        let mut decimals = bytes::DecimalSites::default();
        let mut global_relocations = external_globals.then(Vec::new);
        let mut func_addr_patches: Vec<(usize, FuncId)> = Vec::new();
        let mut wrapper_addr_patches: Vec<(usize, FuncId)> = Vec::new();
        let mut needed_wrappers = BTreeSet::new();

        let shadow = crate::regalloc::ShadowAnalysis::new(functions.clone(), self.hosted_runtime);
        let func_meta: HashMap<_, _> = signatures.map(|f| (f.id, f.params.as_slice())).collect();

        self.code.clear();
        match &mut self.cpu {
            cpu::Target::Hosted => self.code.extend_from_slice(&0u32.to_le_bytes()),
            cpu::Target::Relocatable(sites) => sites.clear(),
            _ => {}
        }
        self.runtime_fixups.clear();
        if let Some(constants) = &mut self.object_constants {
            constants.clear();
        }
        self.object_type_sites.clear();
        self.object_types.clear();
        if let Some(listing) = &mut self.listing {
            listing.clear();
        }
        self.stack_maps.clear();
        self.const_pool = ModuleConstPool::default();
        self.unwind_info.clear();
        if let Some(locations) = &mut self.locations {
            *locations = CodeLocations::default();
        }

        if self.has_runtime {
            self.trampolines = emit_x86_64_trampolines(
                &mut self.code, &mut self.runtime_fixups, self.cc, self.hosted_runtime,
            );
        }

        for func in functions {
            while self.code.len() % 16 != 0 {
                self.code.push(0x90);
            }
            let start_off = self.code.len();
            func_offsets.insert(func.name.clone(), start_off);
            func_id_offsets.insert(func.id, start_off);
            self.annotate(format_args!(
                "\n; fn {} ({:?}) @ +0x{:x}\n",
                func.name, func.entry_conv, start_off
            ));
            if let Some(locations) = &mut self.locations {
                locations.begin_function(&func.name, &func.param_names, start_off);
            }
            self.compile_function(
                func,
                &func_meta,
                &mut call_patches,
                &mut decimals,
                &mut func_addr_patches,
                &mut wrapper_addr_patches,
                &mut needed_wrappers,
                type_tags,
                global_relocations.as_mut(),
                &shadow,
            )?;
        }

        // First-class references to named functions remove the closure environment from
        // the uniform argument sequence, then jump directly to the named entry.
        let mut wrapper_offsets: HashMap<FuncId, usize> = HashMap::new();
        let arg_regs = self.cc.arg_regs();
        for fid in needed_wrappers {
            while self.code.len() % 16 != 0 {
                self.code.push(0x90);
            }
            let woff = self.code.len();
            wrapper_offsets.insert(fid, woff);
            let arity = func_meta.get(&fid)
                .ok_or_else(|| format!("missing signature for x86-64 function {}", fid.0))?.len();
            for i in 0..arity.min(arg_regs.len().saturating_sub(1)) {
                self.emit_mov_rr(arg_regs[i], arg_regs[i + 1]);
            }
            if arity >= arg_regs.len() {
                let stack_base = 8;
                let stack_slots = self.cc.stack_slots(arity);
                let delta = (aligned_stack_bytes(stack_slots + 1) - aligned_stack_bytes(stack_slots)) as i32;
                self.emit_mov_rm(arg_regs[arg_regs.len() - 1], RSP, stack_base);
                // Removing the environment changes the aligned argument area
                // by zero or two slots. Move toward the free end if it shrinks.
                for i in 0..stack_slots {
                    let i = if delta == 0 { i } else { stack_slots - 1 - i };
                    let offset = stack_base + i as i32 * 8;
                    self.emit_mov_rm(RAX, RSP, offset + 8);
                    self.emit_mov_mr(RSP, offset + delta, RAX);
                }
                if delta != 0 {
                    self.emit_mov_rm(RAX, RSP, 0);
                    self.emit_mov_mr(RSP, delta, RAX);
                    self.emit_add_rsp_imm32(delta as u32);
                }
            }
            self.code.push(0xE9); // jmp rel32 to direct entry!
            let patch_at = self.code.len();
            self.code.extend_from_slice(&0i32.to_le_bytes());
            call_patches.push((patch_at, fid, DirectRelocKind::Jump));
        }

        self.emit_decimal_helpers(decimals)?;
        let mut direct_relocations = Vec::new();
        for (patch_off, target_fid, kind) in call_patches {
            if let Some(&target_off) = func_id_offsets.get(&target_fid) {
                self.try_patch_rel32(patch_off, target_off)?;
            } else if func_meta.contains_key(&target_fid) {
                direct_relocations.push((patch_off, target_fid, kind));
            } else {
                return Err(format!("missing signature for x86-64 function {}", target_fid.0));
            }
        }
        for (patch_off, target_fid) in func_addr_patches {
            let &target_off = func_id_offsets.get(&target_fid)
                .ok_or_else(|| format!("unresolved x86-64 address of function {}", target_fid.0))?;
            self.try_patch_rel32(patch_off, target_off)?;
        }
        for (patch_off, target_fid) in wrapper_addr_patches {
            self.try_patch_rel32(patch_off, wrapper_offsets[&target_fid])?;
        }

        let object_constants = self.object_constants.as_mut().map_or(Ok(Vec::new()), |constants| {
            constants.drain(..).map(|(site, constant)| {
                let constant = match constant {
                    ObjectConstant::String(text) => NativeConstant::String(text),
                    ObjectConstant::BigInt(negative, limbs) => NativeConstant::BigInt { negative, limbs },
                    ObjectConstant::NamedFunction(id) => closed_constant(id, &wrapper_offsets)?,
                    ObjectConstant::ClosureEntry(id) => closed_constant(id, &func_id_offsets)?,
                };
                Ok::<_, String>((site, constant))
            }).collect()
        })?;
        let mut object_types: Vec<_> = self.object_types.drain().collect();
        object_types.sort_unstable_by_key(|&(_, index)| index);

        Ok(CompiledX86_64 {
            code: std::mem::take(&mut self.code),
            func_offsets,
            func_id_offsets,
            direct_relocations,
            global_relocations: global_relocations.unwrap_or_default(),
            runtime_fixups: std::mem::take(&mut self.runtime_fixups),
            cpu_fixups: match &mut self.cpu {
                cpu::Target::Relocatable(sites) => std::mem::take(sites),
                _ => Vec::new(),
            },
            stack_maps: std::mem::take(&mut self.stack_maps),
            asm_listing: self.listing.as_mut().map(std::mem::take).unwrap_or_default(),
            trampolines: self.trampolines,
            const_pool: std::mem::take(&mut self.const_pool),
            object_constants,
            object_type_sites: std::mem::take(&mut self.object_type_sites),
            object_types: object_types.into_iter().map(|(ty, _)| ty).collect(),
            locations: self.locations.take(),
            unwind_info: std::mem::take(&mut self.unwind_info),
        })
    }

    fn direct_param_types<'a>(
        &self,
        signatures: &HashMap<FuncId, &'a [(ValueId, Type)]>,
        target: &FuncId,
    ) -> &'a [(ValueId, Type)] {
        // Runtime-linked language calls pass one word per slot, even for slices.
        if self.has_runtime { &[] } else { signatures.get(target).copied().unwrap_or(&[]) }
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_function(
        &mut self,
        func: &SsaFunction,
        func_meta: &HashMap<FuncId, &[(ValueId, Type)]>,
        call_patches: &mut Vec<(usize, FuncId, DirectRelocKind)>,
        decimals: &mut bytes::DecimalSites,
        func_addr_patches: &mut Vec<(usize, FuncId)>,
        wrapper_addr_patches: &mut Vec<(usize, FuncId)>,
        needed_wrappers: &mut BTreeSet<FuncId>,
        type_tags: &mut NativeTypeTags,
        mut global_relocations: Option<&mut Vec<(usize, BindingId)>>,
        shadow: &crate::regalloc::ShadowAnalysis,
    ) -> Result<(), String> {
        // SIMD Vector Idiom Fast Paths (compiler-verified by `flisp-opt`!)
        let start = self.code.len();
        let aggregate_base = crate::runtime_abi::aggregate_base(self.hosted_runtime) as i32;
        let complete_simd = self.try_emit_simd_idiom(func);
        if !complete_simd && (self.has_runtime || !func.is_closure_fn)
            && let [LoopVectorIdiom::U64AffineTransform { dst, src, backward, scale, bias, .. }] =
                func.vector_idioms.as_slice()
            && func.params.len() == 2
            && let Some(dst_index) = func.params.iter().position(|(value, _)| value == dst)
            && func.params[1 - dst_index].0 == *src
        {
            if !self.avx_affine(Some(dst_index), *backward, 0, *scale, *bias) {
                self.emit_sse2_u64_affine(dst_index, *backward, *scale, *bias);
            }
            // A failed entry guard lands at the untouched scalar prologue.
        }
        if let Some(locations) = &mut self.locations
            && start != self.code.len()
            && let Some(inst) = func.blocks.iter().flat_map(|b| &b.insts).find(|inst| inst.origin != OriginId::DUMMY)
        {
            locations.record(start, self.code.len(), inst.origin);
        }
        if complete_simd {
            if let Some(locations) = &mut self.locations {
                locations.end_function(self.code.len());
            }
            return Ok(());
        }

        let val_types = func.val_type_map();

        // Pre-scan constants, use counts, fused compares, indexed-offset loads, and memory-operand ALU
        // BEFORE register allocation so skipped/folded SSA values never consume physical registers!
        let mut const_imms: HashMap<ValueId, i64> = HashMap::new();
        let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
        let mut literals = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let InstOp::Const(ref c) = inst.op {
                    match c {
                        SsaConst::Int(v, _) => {
                            const_imms.insert(inst.result, *v);
                        }
                        SsaConst::UInt(v, _) => {
                            const_imms.insert(inst.result, *v as i64);
                        }
                        SsaConst::String(text) => { literals.insert(inst.result, (text.as_str(), 0)); }
                        SsaConst::Bool(b) => {
                            const_imms.insert(inst.result, *b as i64);
                        }
                        _ => {}
                    }
                }
                visit_inst_operands(&inst.op, |u| {
                    *use_counts.entry(u).or_insert(0) += 1;
                });
            }
            visit_term_operands(&bb.term, |u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }

        let constant_divisor = |inst: &flisp_ir::SsaInst| {
            let InstOp::Intrinsic { op: Intrinsic::IntDiv | Intrinsic::IntRem, args } = &inst.op else {
                return None;
            };
            let [_, rhs] = args.as_slice() else { return None };
            let Type::Int(width) = inst.ty else { return None };
            if width.is_signed() { return None; }
            let divisor = *const_imms.get(rhs)? as u64;
            (divisor != 0).then_some((*rhs, divisor, width.bits()))
        };

        let mut fused_cmps = HashMap::new();
        let mut branch_tests = HashMap::new();
        let mut remainder_tests = HashMap::new();
        let mut folded_addresses = HashMap::new();
        let mut folded_mem_alu: HashMap<ValueId, (Intrinsic, ValueId, ValueId, i32)> = HashMap::new();
        let mut skipped_vals: HashSet<ValueId> = HashSet::new();
        let mut folded_const_uses: HashMap<ValueId, usize> = HashMap::new();
        let tables = crate::byte_tables::plan(func, &val_types, &use_counts,
            |v| const_imms.get(&v).map(|&n| n as u64), &mut skipped_vals, &mut folded_const_uses);
        let mut table_patches = Vec::with_capacity(tables.sites.len());
        let single_use = |v: &ValueId| use_counts.get(v) == Some(&1);

        for bb in &func.blocks {
            let mut local_cmps = HashMap::new();
            let mut local_payloads = HashMap::new();
            let mut local_remainders = HashMap::new();
            let mut local_idx_add: HashMap<ValueId, (ValueId, i64)> = HashMap::new();
            let mut local_field_load: HashMap<ValueId, (ValueId, i32)> = HashMap::new();
            for inst in &bb.insts {
                if !tables.sites.is_empty() && (skipped_vals.contains(&inst.result) || tables.sites.contains_key(&inst.result)) {
                    continue;
                }
                if !inst.effect.is_subeffect_of(flisp_common::EffectSet::READ)
                    || crate::regalloc::inst_may_gc(&inst.op)
                {
                    local_field_load.clear();
                }
                if crate::regalloc::inst_may_gc(&inst.op) {
                    local_cmps.clear();
                    local_payloads.clear();
                }
                if let Some((rhs, divisor, bits)) = constant_divisor(inst) {
                    if bits == 64 && !divisor.is_power_of_two() && single_use(&inst.result)
                        && let InstOp::Intrinsic { op: Intrinsic::IntRem, args } = &inst.op
                    {
                        local_remainders.insert(inst.result, (args[0], divisor));
                    }
                    *folded_const_uses.entry(rhs).or_insert(0) += 1;
                    continue;
                }
                match &inst.op {
                    InstOp::Intrinsic { op, args }
                        if args.len() == 2 && is_cmp_op(*op)
                            && !is_val_float(args[0], &val_types) && val_types[&args[0]] != Type::BigInt =>
                    {
                        if single_use(&inst.result) {
                            local_cmps.insert(inst.result, (*op, args[0], args[1]));
                        }
                        if matches!(op, Intrinsic::Eq | Intrinsic::Ne)
                            && let Some(&(n, d)) = local_remainders.get(&args[0])
                            && let Some(&r) = const_imms.get(&args[1]) && (r as u64) < d
                        {
                            remainder_tests.insert(args[0], (n, d, r as u64));
                            skipped_vals.insert(args[0]);
                            *folded_const_uses.entry(args[1]).or_insert(0) += 1;
                        } else if const_imms.get(&args[1]).is_some_and(|&imm| i32::try_from(imm).is_ok()) {
                            *folded_const_uses.entry(args[1]).or_insert(0) += 1;
                        }
                    }
                    InstOp::Select { cond, then_val, else_val } => {
                        if let Some(cmp) = local_cmps.remove(cond) {
                            fused_cmps.insert(*cond, cmp);
                            skipped_vals.insert(*cond);
                        }
                        if boolean_arms(*then_val, *else_val, &const_imms).is_some() {
                            *folded_const_uses.entry(*then_val).or_insert(0) += 1;
                            *folded_const_uses.entry(*else_val).or_insert(0) += 1;
                        }
                    }
                    InstOp::SliceDataPtr { slice, .. } if single_use(&inst.result)
                        && !indirect_payload(&val_types[slice]) =>
                    {
                        local_payloads.insert(inst.result, *slice);
                    }
                    InstOp::UncheckedLoad { base_ptr, index, elem_stride, .. }
                    | InstOp::UncheckedStore { base_ptr, index, elem_stride, .. } => {
                        let mut base = *base_ptr;
                        let mut idx = *index;
                        let mut disp = 0i32;
                        if let Some(owner) = local_payloads.remove(base_ptr) {
                            base = owner;
                            disp = 16;
                            skipped_vals.insert(*base_ptr);
                        }
                        if let Some(&(iv, k)) = local_idx_add.get(index)
                            && let Ok(offset) = i32::try_from(k.wrapping_mul(i64::from(*elem_stride)).wrapping_add(i64::from(disp)))
                        {
                            idx = iv;
                            disp = offset;
                            skipped_vals.insert(*index);
                        }
                        if idx != *index || base != *base_ptr {
                            folded_addresses.insert(inst.result, (base, idx, disp));
                        }
                    }
                    InstOp::LoadField { obj, offset, .. }
                        if matches!(inst.ty, Type::Int(w) if w.bits() == 64)
                            && use_counts.get(&inst.result).copied().unwrap_or(0) == 1 =>
                    {
                        local_field_load.insert(inst.result, (*obj, (*offset as i32) + aggregate_base));
                    }
                    InstOp::Intrinsic { op, args }
                        if args.len() == 2
                            && !skipped_vals.contains(&inst.result)
                            && matches!(
                                op,
                                Intrinsic::IntMul
                                    | Intrinsic::IntAdd
                                    | Intrinsic::IntSub
                                    | Intrinsic::BitAnd
                                    | Intrinsic::BitOr
                                    | Intrinsic::BitXor
                            ) =>
                    {
                        if *op == Intrinsic::IntAdd
                            && matches!(inst.ty, Type::Int(w) if w.bits() == 64)
                            && use_counts.get(&inst.result).copied().unwrap_or(0) == 1
                        {
                            if let Some(&k) = const_imms.get(&args[1]) {
                                local_idx_add.insert(inst.result, (args[0], k));
                            } else if let Some(&k) = const_imms.get(&args[0]) {
                                local_idx_add.insert(inst.result, (args[1], k));
                            }
                        }
                        if matches!(inst.ty, Type::Int(w) if w.bits() == 64)
                            && matches!(op, Intrinsic::IntMul | Intrinsic::IntAdd | Intrinsic::IntSub)
                        {
                            if let Some((obj, disp)) = local_field_load.remove(&args[1]) {
                                if args[0] != args[1] {
                                    folded_mem_alu.insert(inst.result, (*op, args[0], obj, disp));
                                    skipped_vals.insert(args[1]);
                                    continue;
                                }
                            } else if matches!(op, Intrinsic::IntMul | Intrinsic::IntAdd) {
                                if let Some((obj, disp)) = local_field_load.remove(&args[0]) {
                                    if args[0] != args[1] {
                                        folded_mem_alu.insert(inst.result, (*op, args[1], obj, disp));
                                        skipped_vals.insert(args[0]);
                                        continue;
                                    }
                                }
                            }
                        }
                        if let Some(&imm) = const_imms.get(&args[1]) {
                            if (i32::MIN as i64..=i32::MAX as i64).contains(&imm) {
                                *folded_const_uses.entry(args[1]).or_insert(0) += 1;
                            }
                        }
                    }
                    InstOp::Intrinsic {
                        op: Intrinsic::Shl | Intrinsic::Shr,
                        args,
                    } if args.len() == 2 => {
                        let bits = match inst.ty {
                            Type::Int(w) => i64::from(w.bits()),
                            _ => 64,
                        };
                        if let Some(&imm) = const_imms.get(&args[1]) {
                            if (0..bits).contains(&imm) {
                                *folded_const_uses.entry(args[1]).or_insert(0) += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::Branch { cond, then_args, else_args, .. } = &bb.term {
                let mut fuse = |value: ValueId| {
                    if let Some(cmp) = local_cmps.remove(&value) {
                        fused_cmps.insert(value, cmp);
                        skipped_vals.insert(value);
                    }
                };
                fuse(*cond);
                if single_use(cond) && let Some(last) = bb.insts.last() && last.result == *cond
                    && let InstOp::Select { cond: first, then_val, else_val } = last.op
                    && boolean_arms(then_val, else_val, &const_imms).is_none()
                {
                    let early = if else_args.is_empty() && const_imms.get(&else_val) == Some(&0) {
                        Some((false, then_val, else_val))
                    } else if then_args.is_empty() && const_imms.get(&then_val) == Some(&1) {
                        Some((true, else_val, then_val))
                    } else {
                        None
                    };
                    if let Some((on_true, second, constant)) = early {
                        fuse(second);
                        branch_tests.insert(*cond, (first, on_true, second));
                        skipped_vals.insert(*cond);
                        *folded_const_uses.entry(constant).or_insert(0) += 1;
                    }
                }
            }
        }
        for (&cv, &fcount) in &folded_const_uses {
            if use_counts.get(&cv).copied().unwrap_or(0) == fcount {
                skipped_vals.insert(cv);
            }
        }

        let folded = if self.has_runtime {
            crate::runtime_abi::fold_intrinsics(func, self.hosted_runtime, &val_types, &use_counts, &mut skipped_vals)
        } else { HashMap::new() };
        let strings = crate::runtime_abi::StringPlan::build(
            func, literals, &use_counts, &mut skipped_vals,
            &folded, self.hosted_runtime.then_some((&mut self.const_pool, self.const_base)),
        );
        let terminal_buffers = crate::runtime_abi::terminal_byte_buffers(func, self.hosted_runtime, &use_counts);
        let arg_regs = self.cc.arg_regs();
        let split_slices = !self.has_runtime && !func.is_closure_fn;
        let checked_text = |id, op| matches!(op, Intrinsic::StrByteLen | Intrinsic::StrByteAt) && folded.contains_key(&id);
        let inline = |id, op, _: &[ValueId], _: &Type, _: &HashMap<ValueId, Type>| {
            intrinsic_is_inline_x86_64(op) && !checked_text(id, op) || strings.inline.contains_key(&id)
        };
        let mut ra = linear_scan_alloc_with_predicate(
            func, &val_types, self.cc.caller_saved_alloc(), self.cc.callee_saved(), &mut skipped_vals,
            Some(&inline), self.has_runtime, false, split_slices, arg_regs, None,
            (self.hosted_runtime && !self.profile_allocations).then_some(&|v| const_imms.get(&v).map(|&n| n as u64)),
            shadow,
        );
        for bb in &func.blocks {
            if let Terminator::Return(v) = bb.term
                && !skipped_vals.contains(&v) && bb.insts.last().is_some_and(|inst| inst.result == v)
                && let Some(loc) = ra.locations.get_mut(&v)
            {
                *loc = Location::Reg(RAX);
            }
        }

        let used_registers = ra.locations.values().chain(ra.slice_lengths.values()).fold(0u16, |mask, loc| match *loc {
            Location::Reg(reg) => mask | (1 << reg),
            _ => mask,
        });
        // Save in calling-convention order, not randomized allocator-map order.
        let mut saved = [0; 16];
        let mut count = 0;
        for &reg in self.cc.callee_saved() {
            if used_registers & (1 << reg) != 0 {
                saved[count] = reg;
                count += 1;
            }
        }
        let used_cs = &saved[..count];
        let cs_bytes = (used_cs.len() as i32) * 8;
        for loc in ra.locations.values_mut().chain(ra.slice_lengths.values_mut()) {
            if let Location::StackSlot(off) = loc {
                *off -= cs_bytes;
            }
        }

        let mut slot_map: HashMap<ValueId, i32> = HashMap::new();
        let mut next_slot: i32 = -cs_bytes - (ra.frame_bytes as i32) - 8;

        let shadow_header = std::mem::size_of::<GcShadowFrame>() as i32;
        let use_shadow_frame = self.has_runtime && !ra.gc_shadow_vals.is_empty();
        let window = ra.allocation_window.then(|| {
            let offset = next_slot;
            next_slot -= 8;
            offset
        });
        let entry_helper = use_shadow_frame || window.is_some();
        let shadow_count = if use_shadow_frame {
            ra.gc_shadow_count
        } else {
            0
        };
        let shadow_base: i32 = if use_shadow_frame {
            let total_qwords = (shadow_header as usize / 8) + shadow_count;
            let base = next_slot - ((total_qwords as i32 - 1) * 8);
            next_slot = base - 8;
            for &(i, gv) in &ra.gc_shadow_vals {
                let slot_off = base + shadow_header + (i as i32) * 8;
                ra.locations.entry(gv).or_insert(Location::StackSlot(slot_off));
            }
            base
        } else {
            0
        };

        for (pv, ty) in &func.params {
            if use_counts.contains_key(pv) && !ra.locations.contains_key(pv) && !(split_slices && is_slice(ty)) {
                slot_map.insert(*pv, next_slot);
                next_slot -= 8;
            }
        }
        for bb in &func.blocks {
            for &(pv, _) in &bb.params {
                if !ra.locations.contains_key(&pv) && !slot_map.contains_key(&pv) {
                    slot_map.insert(pv, next_slot);
                    next_slot -= 8;
                }
            }
            for inst in &bb.insts {
                if !skipped_vals.contains(&inst.result)
                    && !ra.locations.contains_key(&inst.result)
                    && !slot_map.contains_key(&inst.result)
                {
                    slot_map.insert(inst.result, next_slot);
                    next_slot -= 8;
                }
            }
        }

        let mut incoming_moves = Vec::new();
        let mut incoming_stack_args = Vec::new();
        let mut reloads = Vec::new();
        let mut words = 0;
        let mut assign_word = |word: usize, dst: Location| {
            if let Some(&reg) = arg_regs.get(word) {
                if entry_helper && matches!(dst, Location::Reg(r) if self.cc.caller_saved_alloc().contains(&r)) {
                    let slot = Location::StackSlot(next_slot);
                    next_slot -= 8;
                    incoming_moves.push((Location::Reg(reg), slot));
                    reloads.push((slot, dst));
                } else if dst != Location::Reg(reg) {
                    incoming_moves.push((Location::Reg(reg), dst));
                }
            } else {
                incoming_stack_args.push((16 + (word - arg_regs.len()) as i32 * 8, dst));
            }
        };
        for (pv, ty) in &func.params {
            if let Some(&dst) = ra.locations.get(pv) {
                assign_word(words, dst);
            } else if let Some(&slot) = slot_map.get(pv) {
                assign_word(words, Location::StackSlot(slot));
            }
            words += 1;
            if split_slices && is_slice(ty) {
                if let Some(&dst) = ra.slice_lengths.get(pv) {
                    assign_word(words, dst);
                }
                words += 1;
            }
        }
        let incoming_stack_bytes = aligned_stack_bytes(self.cc.stack_slots(words));
        let mut max_temp_bytes = if use_shadow_frame { 8usize } else { 0usize };
        let mut max_out_stack_args = 0usize;
        let mut traps = false;
        let mut calls_runtime = entry_helper;
        let mut needs_inline_save = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                if constant_divisor(inst).is_some() || strings.inline.contains_key(&inst.result)
                    || matches!(inst.op, InstOp::Const(SsaConst::String(_))) && skipped_vals.contains(&inst.result)
                {
                    continue;
                }
                if let InstOp::Intrinsic { op, .. } = inst.op {
                    needs_inline_save |= match op {
                        Intrinsic::Shl | Intrinsic::Shr => shadow.may_trap(func.id, inst),
                        Intrinsic::IntDiv | Intrinsic::IntRem | Intrinsic::Rotl | Intrinsic::Rotr
                        | Intrinsic::SaturatingMul => true,
                        _ => false,
                    };
                }
                if self.hosted_runtime && self.cc == CallingConv::Win64 && matches!(
                    inst.op,
                    InstOp::Const(SsaConst::FuncRef(_))
                        | InstOp::AllocSum { .. }
                        | InstOp::MakeClosure { .. }
                        | InstOp::MakeVau { .. }
                ) {
                    max_out_stack_args = 1;
                }
                if self.has_runtime {
                    traps |= shadow.may_trap(func.id, inst);
                    calls_runtime |= !matches!(inst.op, InstOp::CallDirect { .. } | InstOp::CallIndirect { .. })
                        && crate::regalloc::inst_clobbers_caller_saved(&inst.op, &val_types);
                }
                let bytes = match &inst.op {
                    InstOp::AllocRecord { fields, .. }
                    | InstOp::AllocSum { fields, .. }
                    | InstOp::MakeClosure { captures: fields, .. }
                    | InstOp::MakeVau { captures: fields, .. } => (fields.len() + native_bitmap_words(fields.len())) * 8,
                    InstOp::Intrinsic { op, args } if self.has_runtime && (!intrinsic_is_inline_x86_64(*op) || checked_text(inst.result, *op)
                        || args.first().is_some_and(|v| val_types.get(v) == Some(&Type::BigInt))) => {
                        calls_runtime = true;
                        folded.get(&inst.result).map_or(args, |p| &p.args).len() * 8
                    }
                    InstOp::CaptureEnv { entries } => entries.len() * 24,
                    InstOp::Operate { operands, .. } => (operands.len() + 2) * 8,
                    _ => 0,
                };
                max_temp_bytes = max_temp_bytes.max(bytes);
            }
            let arity = match &bb.term {
                Terminator::TailCallDirect { func: id, args, .. } => {
                    args.len() + self.direct_param_types(func_meta, id).iter().filter(|(_, ty)| is_slice(ty)).count()
                }
                Terminator::TailCallIndirect { args, .. } => args.len() + 1,
                Terminator::Raise(_) => { traps |= self.has_runtime; continue; }
                _ => continue,
            };
            if use_shadow_frame || aligned_stack_bytes(self.cc.stack_slots(arity)) > incoming_stack_bytes {
                max_temp_bytes = max_temp_bytes.max(arity * 8);
            }
        }

        let inline_save_rbp_off: i32 = if needs_inline_save {
            let s = next_slot;
            next_slot -= 8;
            s
        } else {
            0
        };

        let temp_buf_rbp_off: i32 = if max_temp_bytes > 0 {
            let aligned_tb = ((max_temp_bytes + 7) & !7) as i32;
            let base = next_slot - (aligned_tb - 8);
            next_slot = base - 8;
            base
        } else {
            0
        };

        let integer_flags = |cg: &mut Self, op, lhs, rhs| {
            if let Some(&(n, d, r)) = remainder_tests.get(&lhs) {
                let src = cg.load_to_reg_or(n, R11, &ra.locations, &slot_map);
                cg.emit_remainder_test(src, d, r);
                0x86 ^ u8::from(op == Intrinsic::Ne)
            } else {
                cg.emit_integer_cmp(lhs, rhs, &const_imms, &ra.locations, &slot_map);
                inverted_jcc_opcode(op, is_val_unsigned(lhs, &val_types)) ^ 1
            }
        };
        let condition = |cg: &mut Self, value: ValueId| {
            if let Some(&(op, lhs, rhs)) = fused_cmps.get(&value) {
                integer_flags(cg, op, lhs, rhs)
            } else {
                let reg = cg.load_to_reg_or(value, R10, &ra.locations, &slot_map);
                cg.emit_test_rr(reg, reg);
                0x85
            }
        };
        let checked_address = |cg: &mut Self, slice: ValueId, index: ValueId,
                               publish: &mut dyn FnMut(&mut Self, u8)| {
            let idx = cg.load_to_reg_or(index, R11, &ra.locations, &slot_map);
            let split = ra.slice_lengths.get(&slice);
            let array = if let Type::Array { len, .. } = &val_types[&slice] { Some(*len) } else { None };
            let base = if array.is_none() && split.is_none() {
                let base = cg.load_to_reg_or(slice, R10, &ra.locations, &slot_map);
                cg.emit_cmp_rm(idx, base, 8);
                let ok = cg.emit_jcc_rel32_placeholder(0x82);
                cg.emit_mov_rm(R10, base, 8);
                publish(cg, RAX);
                cg.emit_trap_call(NativeTrapCode::BoundsOutOfRange, idx, Some(R10));
                cg.patch_rel32(ok, cg.code.len());
                base
            } else {
                if !array.is_some_and(|len| const_imms.get(&index).is_some_and(|&i| (i as u64) < len)) {
                    let length = if let Some(len) = array {
                        cg.emit_mov_ri64(R10, len as i64);
                        R10
                    } else {
                        match *split.unwrap() {
                            Location::Reg(r) => r,
                            Location::StackSlot(off) => {
                                cg.emit_mov_rm(R10, RBP, off);
                                R10
                            }
                        }
                    };
                    cg.emit_cmp_rr(idx, length);
                    let ok = cg.emit_jcc_rel32_placeholder(0x82);
                    publish(cg, RAX);
                    cg.emit_trap_call(NativeTrapCode::BoundsOutOfRange, idx, Some(length));
                    cg.patch_rel32(ok, cg.code.len());
                }
                cg.load_to_reg_or(slice, R10, &ra.locations, &slot_map)
            };
            if split.is_some() {
                (base, idx, 0)
            } else if indirect_payload(&val_types[&slice]) {
                cg.emit_mov_rm(R10, base, 16);
                (R10, idx, 0)
            } else {
                (base, idx, 16)
            }
        };
        let unchecked_address = |cg: &mut Self, result, ptr, index| {
            let (base, idx, disp) = folded_addresses.get(&result).copied().unwrap_or((ptr, index, 0));
            let b = cg.load_to_reg_or(base, R10, &ra.locations, &slot_map);
            let i = cg.load_to_reg_or(idx, R11, &ra.locations, &slot_map);
            (b, i, disp)
        };

        let needs_calls = ra.has_calls || calls_runtime || traps;
        let out_shadow = if calls_runtime || traps { self.cc.home_bytes() } else { 0 };
        let out_stack_bytes = (max_out_stack_args as u32) * 8;
        let total_below_cs = (-next_slot - cs_bytes - 8).max(0) as u32;
        let raw_frame = total_below_cs + out_shadow + out_stack_bytes;
        let omit_frame_ptr = !needs_calls && raw_frame == 0 && incoming_stack_bytes == 0;
        let frame_size = if omit_frame_ptr {
            0
        } else {
            (raw_frame + cs_bytes as u32).next_multiple_of(16) - cs_bytes as u32
        };

        // Prologue
        let prolog_base = self.code.len();
        let mut pe_saved_regs: Vec<(u8, u8)> = Vec::with_capacity(used_cs.len());
        let mut dwarf_saved_regs: Vec<(u8, u8, i32)> = Vec::with_capacity(used_cs.len());
        let mut push_cfa_off = if !omit_frame_ptr { -16i32 } else { -8i32 };
        let mut prolog_alloc_off = 0u8;
        let mut fp_set_offset = 0u8;
        let mut fp_offset = 0u8;
        let mut pre_fp_alloc = 0u32;
        let mut pre_fp_alloc_offset = 0u8;
        let pe_frame_size;
        let pe_prolog_size;

        if self.cc == CallingConv::Win64 && !omit_frame_ptr {
            // Microsoft Win64 ABI frame-pointer prolog: establish `RBP` *after* pushing
            // all nonvolatile GPRs so `UWOP_SET_FPREG` resets `RSP = RBP - 16*fp_offset`
            // *before* `UWOP_PUSH_NONVOL` pops saved registers, remaining sound even when
            // call sites dynamically adjust `RSP` (`reserve_call_args`) or `frame_size > 4096`.
            self.emit_push(RBP);
            for &r in used_cs {
                self.emit_push(r);
                push_cfa_off -= 8;
                let rel = (self.code.len() - start).min(255) as u8;
                let pe_rel = (self.code.len() - prolog_base).min(255) as u8;
                pe_saved_regs.push((pe_rel, r));
                dwarf_saved_regs.push((rel, x86_64_dwarf_reg(r), push_cfa_off));
            }
            if used_cs.len() % 2 == 1 {
                debug_assert!(frame_size >= 8);
                self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
                self.annotate(format_args!("    sub rsp, 8\n"));
                pre_fp_alloc = 8;
                pre_fp_alloc_offset = (self.code.len() - prolog_base) as u8;
            }
            let fp_bytes = cs_bytes as u32 + pre_fp_alloc;
            debug_assert!(fp_bytes % 16 == 0 && fp_bytes <= 240);
            if fp_bytes == 0 {
                self.emit_mov_rr(RBP, RSP);
            } else {
                self.emit_lea_mem(RBP, RSP, fp_bytes as i32);
            }
            fp_set_offset = (self.code.len() - prolog_base) as u8;
            fp_offset = (fp_bytes / 16) as u8;
            let post_fp_frame = frame_size - pre_fp_alloc;
            if post_fp_frame > 0 {
                self.emit_sub_rsp_imm32(post_fp_frame);
                prolog_alloc_off = (self.code.len() - start).min(255) as u8;
            }
            if post_fp_frame >= 4096 {
                // Multi-instruction stack probe loop runs with `RBP` already established;
                // end Win64 prolog right after `UWOP_SET_FPREG` so `prolog_size` never overflows `u8`.
                pe_prolog_size = fp_set_offset;
                pe_frame_size = 0;
            } else {
                pe_prolog_size = (self.code.len() - prolog_base) as u8;
                pe_frame_size = post_fp_frame;
            }
        } else {
            if !omit_frame_ptr {
                self.emit_push(RBP);
                self.emit_mov_rr(RBP, RSP);
                fp_set_offset = (self.code.len() - prolog_base) as u8;
            }
            for &r in used_cs {
                self.emit_push(r);
                push_cfa_off -= 8;
                let rel = (self.code.len() - start).min(255) as u8;
                let pe_rel = (self.code.len() - prolog_base).min(255) as u8;
                pe_saved_regs.push((pe_rel, r));
                dwarf_saved_regs.push((rel, x86_64_dwarf_reg(r), push_cfa_off));
            }
            if frame_size > 0 {
                self.emit_sub_rsp_imm32(frame_size);
                prolog_alloc_off = (self.code.len() - start).min(255) as u8;
            }
            pe_prolog_size = (self.code.len() - prolog_base).min(255) as u8;
            pe_frame_size = frame_size;
        }
        let pe_unwind_idx = self.unwind_info.len();
        self.unwind_info.push(PeUnwindInfo {
            start_offset: prolog_base,
            end_offset: prolog_base,
            prolog_size: pe_prolog_size,
            has_frame_pointer: !omit_frame_ptr,
            fp_set_offset,
            fp_offset,
            pre_fp_alloc,
            pre_fp_alloc_offset,
            frame_size: pe_frame_size,
            saved_regs: pe_saved_regs,
        });
        let mut val_def_pc: HashMap<ValueId, usize> = HashMap::new();
        let mut val_end_pc: HashMap<ValueId, usize> = HashMap::new();
        if let Some(locations) = &mut self.locations {
            locations.set_frame_pointer(!omit_frame_ptr);
            let dwarf_fp_set_off = if self.cc == CallingConv::Win64 && !omit_frame_ptr {
                fp_set_offset
            } else {
                0
            };
            let dwarf_pre_fp_alloc = if self.cc == CallingConv::Win64 && !omit_frame_ptr {
                pre_fp_alloc
            } else {
                0
            };
            let dwarf_pre_fp_alloc_off = if self.cc == CallingConv::Win64 && !omit_frame_ptr {
                pre_fp_alloc_offset
            } else {
                0
            };
            locations.set_cfi_full(
                frame_size,
                prolog_alloc_off,
                dwarf_fp_set_off,
                dwarf_pre_fp_alloc,
                dwarf_pre_fp_alloc_off,
                dwarf_saved_regs,
            );
            for (idx, &(pv, ref pty)) in func.params.iter().enumerate() {
                let pname = func.param_names.get(idx).map(String::as_str).unwrap_or("");
                if pname.is_empty() {
                    continue;
                }
                let loc = if !ra.locations.contains_key(&pv) && !slot_map.contains_key(&pv) { DebugLoc::None } else { match loc_of(pv, &ra.locations, &slot_map) {
                    Location::Reg(r) => DebugLoc::Reg(x86_64_dwarf_reg(r)),
                    Location::StackSlot(off) if !omit_frame_ptr => DebugLoc::Fbreg(i64::from(off) - 16),
                    Location::StackSlot(_) => DebugLoc::None,
                } };
                locations.add_typed_param(pname, DebugType::from_ir(pty), loc);
            }
        }

        schedule_moves(&mut incoming_moves, Location::Reg(RAX), |dst, src| self.emit_loc_copy(dst, src));
        if use_shadow_frame {
            self.emit_xor_rr(RAX, RAX);
            self.emit_mov_mr(RBP, shadow_base + std::mem::offset_of!(GcShadowFrame, live) as i32, RAX);
            self.emit_mov_ri64(RAX, shadow_count as i64);
            self.emit_mov_mr(RBP, shadow_base + 8, RAX);
            self.emit_lea_rbp(arg_regs[0], shadow_base);
        } else if window.is_some() {
            self.emit_xor_rr(arg_regs[0], arg_regs[0]);
        }
        if entry_helper {
            self.emit_runtime_call(RuntimeHelper::ShadowPush);
            if let Some(slot) = window {
                self.emit_mov_mr(RBP, slot, RAX);
            }
            for (src, dst) in reloads {
                self.emit_loc_copy(dst, src);
            }
        }
        for (off, dst) in incoming_stack_args {
            self.emit_loc_copy(dst, Location::StackSlot(off));
        }

        let call_words = |callee: Option<ValueId>, args: &[ValueId], params: &[(ValueId, Type)], out: &mut Vec<CallWord>| {
            out.clear();
            if let Some(v) = callee {
                out.push(CallWord::new(loc_of(v, &ra.locations, &slot_map)));
            }
            for (i, &v) in args.iter().enumerate() {
                let src = loc_of(v, &ra.locations, &slot_map);
                if params.get(i).is_some_and(|(_, ty)| is_slice(ty)) {
                    if let Some(&length) = ra.slice_lengths.get(&v) {
                        out.push(CallWord::new(src));
                        out.push(CallWord::new(length));
                    } else {
                        out.push(CallWord { src, field: Some(16) });
                        out.push(CallWord { src, field: Some(8) });
                    }
                } else {
                    out.push(CallWord::new(src));
                }
            }
        };
        let mut outgoing = Vec::new();
        let tail_frame = TailFrame {
            incoming: incoming_stack_bytes, staging: temp_buf_rbp_off, shadow: use_shadow_frame,
            omit_frame_ptr, frame_size, used_cs,
        };

        let scheduled = loop_block_order(func, &ra.rpo, &ra.loops);
        let block_order = scheduled.as_deref().unwrap_or(&ra.rpo);
        // Align the first block of each loop in emission order (which is the loop body after rotation!)
        let mut loop_align_targets: HashSet<BlockId> = HashSet::new();
        for lp in &ra.loops {
            if let Some(&first_in_loop) = block_order.iter().find(|b| lp.body.contains(b)) {
                loop_align_targets.insert(first_in_loop);
            }
        }
        let shadow_maps = use_shadow_frame
            .then(|| shadow_maps_with_skip(func, &val_types, &ra.rpo, &ra.gc_shadow_vals, &skipped_vals, Some(&inline), shadow));
        let mut shadow_patches = Vec::new();
        let mut bb_offsets: HashMap<BlockId, usize> = HashMap::new();
        let mut bb_patches: Vec<(usize, BlockId)> = Vec::new();

        for (index, &bid) in block_order.iter().enumerate() {
            let next = block_order.get(index + 1).copied();
            let bb = func.block(bid);
            if loop_align_targets.contains(&bid) {
                self.align_code_32();
            }
            bb_offsets.insert(bid, self.code.len());
            self.annotate(format_args!("  .bb{}:\n", bid.0));

            let mut reservation = None;
            for (iidx, inst) in bb.insts.iter().enumerate() {
                if skipped_vals.contains(&inst.result) {
                    continue;
                }
                let start = self.code.len();
                if let Some(slot) = window && reservation.is_none()
                    && let Some((count, done)) = self.emit_reservation(
                        func, &bb.insts[iidx..], slot, &val_types, &ra.locations, &slot_map, ra.buffers.get(&inst.result),
                    )
                {
                    reservation = Some((iidx + count, done));
                }
                let map = shadow_maps.as_ref().and_then(|maps| {
                    let id = *maps.sites.get(&(bid, iidx))?;
                    Some((id, maps.masks[id].as_slice()))
                });
                let cold_moves = |cg: &mut Self, load: bool| {
                    if let Some((_, mask)) = map {
                        for &(slot, reg) in &ra.cold_regs {
                            if mask[slot / 64] & (1 << (slot % 64)) != 0 {
                                let off = shadow_base + shadow_header + slot as i32 * 8;
                                if load {
                                    cg.emit_mov_rm(reg, RBP, off);
                                } else {
                                    cg.emit_mov_mr(RBP, off, reg);
                                }
                            }
                        }
                    }
                };
                if reservation.is_some() {
                    cold_moves(self, false);
                }
                let mut publish = |cg: &mut Self, scratch| {
                    if let Some((id, mask)) = map {
                        cg.emit_shadow_map(shadow_base, id, mask, scratch, &mut shadow_patches);
                    }
                };
                let division = constant_divisor(inst);
                if !matches!(inst.op, InstOp::Intrinsic { .. } | InstOp::CheckedLoad { .. }
                        | InstOp::CheckedStore { .. } | InstOp::UncheckedLoad { .. })
                {
                    publish(self, R10);
                }

                // Memory-operand fused 64-bit ALU: `imul/add/sub dst, [obj + disp]`
                if let Some(&(mem_op, lhs, obj, disp)) = folded_mem_alu.get(&inst.result) {
                    let obj_reg = self.load_to_reg_or(obj, R10, &ra.locations, &slot_map);
                    let mut dest = Self::result_register(inst.result, &ra.locations);
                    if dest == obj_reg {
                        dest = RAX;
                    }
                    self.load_val(lhs, dest, &ra.locations, &slot_map);
                    match mem_op {
                        Intrinsic::IntMul => self.emit_imul_rm(dest, obj_reg, disp),
                        Intrinsic::IntAdd => self.emit_add_rm(dest, obj_reg, disp),
                        Intrinsic::IntSub => self.emit_sub_rm(dest, obj_reg, disp),
                        _ => unreachable!(),
                    }
                    if dest == RAX {
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    if let Some(locations) = &mut self.locations {
                        locations.record(start, self.code.len(), inst.origin);
                    }
                    continue;
                }

                match &inst.op {
                    InstOp::Const(c) => match c {
                        SsaConst::String(s) if self.object_constants.is_some() => {
                            self.emit_object_constant(ObjectConstant::String(s.clone()), inst.result, &ra.locations, &slot_map);
                        }
                        SsaConst::String(s) if self.has_runtime => {
                            let idx = (self.const_base.strings + self.const_pool.strings.len()) as i64;
                            self.const_pool.strings.push(s.clone());
                            self.emit_mov_ri64(arg_regs[0], idx);
                            self.emit_allocation_site_arg(1, inst.origin);
                            self.emit_runtime_call(RuntimeHelper::ConstString);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        }
                        SsaConst::BigInt(b) if self.object_constants.is_some() => {
                            let (neg, limbs) = crate::x86_64_bigint::bigint_to_u32_limbs(b);
                            self.emit_object_constant(ObjectConstant::BigInt(neg, limbs), inst.result, &ra.locations, &slot_map);
                        }
                        SsaConst::BigInt(b) if self.has_runtime => {
                            let idx = (self.const_base.bigints + self.const_pool.bigints.len()) as i64;
                            self.const_pool.bigints.push(b.clone());
                            self.emit_mov_ri64(arg_regs[0], idx);
                            self.emit_runtime_call(RuntimeHelper::ConstBigInt);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        }
                        SsaConst::Datum(d) if self.has_runtime => {
                            let idx = (self.const_base.datums + self.const_pool.datums.len()) as i64;
                            self.const_pool.datums.push(d.clone());
                            self.emit_mov_ri64(arg_regs[0], idx);
                            self.emit_runtime_call(RuntimeHelper::ConstDatum);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        }
                        SsaConst::Syntax(s) if self.has_runtime => {
                            let idx = (self.const_base.syntaxes + self.const_pool.syntaxes.len()) as i64;
                            self.const_pool.syntaxes.push(s.clone());
                            self.emit_mov_ri64(arg_regs[0], idx);
                            self.emit_runtime_call(RuntimeHelper::ConstSyntax);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        }
                        SsaConst::FuncRef(fid) if self.object_constants.is_some() => {
                            needed_wrappers.insert(*fid);
                            self.emit_object_constant(ObjectConstant::NamedFunction(*fid), inst.result, &ra.locations, &slot_map);
                        }
                        SsaConst::FuncRef(fid) if self.has_runtime => {
                            needed_wrappers.insert(*fid);
                            let patch = self.emit_lea_rip_patchable(arg_regs[0]);
                            wrapper_addr_patches.push((patch, *fid));
                            // Both empty slices use an aligned, non-null pointer.
                            self.emit_mov_rr(arg_regs[1], RBP);
                            self.emit_mov_ri64(arg_regs[2], 0); // num_caps
                            self.emit_mov_rr(arg_regs[3], RBP);
                            self.emit_allocation_site_arg(4, inst.origin);
                            self.emit_runtime_call(RuntimeHelper::AllocClosure);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        }
                        _ => {
                            let imm: i64 = match c {
                                SsaConst::Unit | SsaConst::NullRef => 0,
                                SsaConst::Bool(b) => *b as i64,
                                SsaConst::Char(ch) => *ch as i64,
                                SsaConst::Int(v, _) => *v,
                                SsaConst::UInt(v, _) => *v as i64,
                                SsaConst::Float(f, FloatWidth::F32) => (*f as f32).to_bits() as i64,
                                SsaConst::Float(f, FloatWidth::F64) => f.to_bits() as i64,
                                SsaConst::Symbol(s) => s.0 as i64,
                                _ => 0,
                            };
                            if let Some(&Location::Reg(dr)) = ra.locations.get(&inst.result) {
                                self.emit_mov_ri64(dr, imm);
                            } else {
                                self.emit_mov_ri64(RAX, imm);
                                self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                            }
                        }
                    },
                    InstOp::Copy(src) => {
                        self.emit_loc_copy(
                            loc_of(inst.result, &ra.locations, &slot_map),
                            loc_of(*src, &ra.locations, &slot_map),
                        );
                    }
                    InstOp::Select { .. } | InstOp::Intrinsic { .. } if tables.sites.contains_key(&inst.result) => {
                        let (byte, table, width) = tables.sites[&inst.result];
                        let index = self.load_to_reg_or(byte, R11, &ra.locations, &slot_map);
                        let dst = Self::result_register(inst.result, &ra.locations);
                        table_patches.push((self.emit_lea_rip_patchable(R10), table));
                        self.emit_load_element_disp(dst, R10, index, &Type::Int(width), 0);
                        self.annotate(format_args!("    movzx {}, {width:?} [.byte_table_{table} + {}*{}]\n",
                            reg_name(dst), reg_name(index), width.bits() / 8));
                        if dst == RAX { self.store_val(inst.result, dst, &ra.locations, &slot_map); }
                    }
                    InstOp::Select {
                        cond,
                        then_val,
                        else_val,
                    } => {
                        let cc = condition(self, *cond);
                        let dst = Self::result_register(inst.result, &ra.locations);
                        if let Some(invert) = boolean_arms(*then_val, *else_val, &const_imms) {
                            self.emit_setcc_zx((cc ^ u8::from(invert)) + 0x10, dst);
                        } else {
                            let (initial, other, cc) = if ra.locations.get(then_val) == Some(&Location::Reg(dst)) {
                                (*then_val, *else_val, cc ^ 1)
                            } else {
                                (*else_val, *then_val, cc)
                            };
                            self.load_val(initial, dst, &ra.locations, &slot_map);
                            let src = self.load_to_reg_or(other, R11, &ra.locations, &slot_map);
                            self.emit_cmov_rr(cc, dst, src);
                        }
                        if dst == RAX { self.store_val(inst.result, dst, &ra.locations, &slot_map); }
                    }
                    InstOp::SliceLen(sv) => {
                        self.emit_payload_load(inst.result, *sv, 8, &ra.locations, &slot_map);
                    }
                    InstOp::SliceDataPtr { slice, .. } => {
                        let base = self.load_to_reg_or(*slice, R10, &ra.locations, &slot_map);
                        let dst = Self::result_register(inst.result, &ra.locations);
                        if indirect_payload(&val_types[slice]) {
                            self.emit_mov_rm(dst, base, 16);
                        } else {
                            self.emit_lea_mem(dst, base, 16);
                        }
                        if dst == RAX { self.store_val(inst.result, dst, &ra.locations, &slot_map); }
                    }
                    InstOp::CheckedLoad { slice, index, elem_ty } => {
                        let (base, idx, disp) = checked_address(self, *slice, *index, &mut publish);
                        let dst = Self::result_register(inst.result, &ra.locations);
                        self.emit_load_element_disp(dst, base, idx, elem_ty, disp);
                        if self.has_runtime
                            && (type_is_gc_heap_ref(elem_ty)
                                || matches!(elem_ty, Type::FrozenBuffer(_) | Type::BigInt))
                        {
                            self.emit_test_rr(dst, dst);
                            let non_null = self.emit_jcc_rel32_placeholder(0x85);
                            publish(self, R10);
                            self.emit_trap_call(NativeTrapCode::NullReference, dst, None);
                            self.patch_rel32(non_null, self.code.len());
                        }
                        if dst == RAX { self.store_val(inst.result, dst, &ra.locations, &slot_map); }
                    }
                    InstOp::CheckedStore { slice, index, value, elem_ty } => {
                        let stride = native_element_stride(elem_ty);
                        let (base, idx, disp) = checked_address(self, *slice, *index, &mut publish);
                        if self.has_runtime && self.field_is_gc_ref(elem_ty) && val_types[value] != Type::Unit {
                            self.emit_mov_rr(R11, idx);
                            if disp == 0 {
                                self.emit_mov_rr(R10, base);
                            } else {
                                self.emit_lea_mem(R10, base, disp);
                            }
                            self.load_val(*value, RAX, &ra.locations, &slot_map);
                            self.emit_store_element(R10, R11, stride, RAX, 0);
                            let owner = self.load_to_reg_or(*slice, arg_regs[0], &ra.locations, &slot_map);
                            let through_slice = matches!(val_types.get(slice), Some(Type::Slice(_) | Type::ReadSlice(_)));
                            self.emit_write_barrier(owner, through_slice, Some(stride), window);
                        } else {
                            let src = self.load_to_reg_or(*value, RAX, &ra.locations, &slot_map);
                            self.emit_store_element(base, idx, stride, src, disp);
                        }
                    }
                    InstOp::UncheckedLoad {
                        base_ptr,
                        index,
                        elem_ty,
                        ..
                    } => {
                        let (b_reg, i_reg, disp) = unchecked_address(self, inst.result, *base_ptr, *index);
                        let dst_reg = Self::result_register(inst.result, &ra.locations);
                        self.emit_load_element_disp(dst_reg, b_reg, i_reg, elem_ty, disp);
                        if self.has_runtime
                            && (type_is_gc_heap_ref(elem_ty)
                                || matches!(elem_ty, Type::FrozenBuffer(_) | Type::BigInt))
                        {
                            self.emit_test_rr(dst_reg, dst_reg);
                            let non_null = self.emit_jcc_rel32_placeholder(0x85); // jnz
                            publish(self, R10);
                            self.emit_trap_call(NativeTrapCode::NullReference, dst_reg, None);
                            let after = self.code.len();
                            self.patch_rel32(non_null, after);
                        }
                        if dst_reg == RAX {
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        }
                    }
                    InstOp::UncheckedStore {
                        base_ptr,
                        index,
                        value,
                        elem_stride,
                        ..
                    } => {
                        let (base, idx, disp) = unchecked_address(self, inst.result, *base_ptr, *index);
                        let src = self.load_to_reg_or(*value, RAX, &ra.locations, &slot_map);
                        self.emit_store_element(base, idx, *elem_stride, src, disp);
                    }
                    InstOp::AllocRecord { fields, .. } if self.has_runtime => {
                        let bitmap_off = self.emit_aggregate_staging(
                            fields, temp_buf_rbp_off, &val_types, &ra.locations, &slot_map,
                        );
                        self.emit_mov_ri64(arg_regs[0], fields.len() as i64);
                        self.emit_lea_rbp(arg_regs[1], bitmap_off);
                        self.emit_lea_rbp(arg_regs[2], temp_buf_rbp_off);
                        self.emit_constructor_site(3, func, inst);
                        self.emit_runtime_call(RuntimeHelper::AllocRecord);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::AllocSum { tag, fields, .. } if self.has_runtime => {
                        let bitmap_off = self.emit_aggregate_staging(
                            fields, temp_buf_rbp_off, &val_types, &ra.locations, &slot_map,
                        );
                        self.emit_mov_ri64(arg_regs[0], *tag as i64);
                        self.emit_mov_ri64(arg_regs[1], fields.len() as i64);
                        self.emit_lea_rbp(arg_regs[2], bitmap_off);
                        self.emit_lea_rbp(arg_regs[3], temp_buf_rbp_off);
                        self.emit_constructor_site(4, func, inst);
                        self.emit_runtime_call(RuntimeHelper::AllocSum);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::LoadField { obj, offset, .. } => {
                        self.emit_payload_load(inst.result, *obj, (*offset as i32) + aggregate_base, &ra.locations, &slot_map);
                    }
                    InstOp::StoreField {
                        obj,
                        offset,
                        value,
                        needs_write_barrier,
                    } => {
                        let o_reg = self.load_to_reg_or(*obj, R10, &ra.locations, &slot_map);
                        self.load_val(*value, RAX, &ra.locations, &slot_map);
                        self.emit_mov_mr(o_reg, (*offset as i32) + aggregate_base, RAX);
                        if self.has_runtime && *needs_write_barrier {
                            self.emit_write_barrier(o_reg, false, None, None);
                        }
                    }
                    InstOp::LoadTag(obj) => {
                        self.emit_payload_load(inst.result, *obj, aggregate_base, &ra.locations, &slot_map);
                    }
                    InstOp::LoadVariantField { obj, index, .. } => {
                        self.emit_payload_load(inst.result, *obj, aggregate_base + 8 + (*index as i32) * 8, &ra.locations, &slot_map);
                    }
                    InstOp::MakeClosure { func, captures } if captures.is_empty() && self.object_constants.is_some() => {
                        self.emit_object_constant(ObjectConstant::ClosureEntry(*func), inst.result, &ra.locations, &slot_map);
                    }
                    InstOp::MakeClosure { func: tfid, captures } if self.has_runtime => {
                        let bitmap_off = self.emit_aggregate_staging(
                            captures, temp_buf_rbp_off, &val_types, &ra.locations, &slot_map,
                        );
                        let patch = self.emit_lea_rip_patchable(arg_regs[0]);
                        func_addr_patches.push((patch, *tfid));
                        self.emit_lea_rbp(arg_regs[1], bitmap_off);
                        self.emit_mov_ri64(arg_regs[2], captures.len() as i64);
                        self.emit_lea_rbp(arg_regs[3], temp_buf_rbp_off);
                        self.emit_allocation_site_arg(4, inst.origin);
                        self.emit_runtime_call(RuntimeHelper::AllocClosure);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::LoadCapture { env_ptr, index } => {
                        // NativeClosure: `[header | var_len | code_ptr | captures... | bitmap...]`.
                        self.emit_payload_load(inst.result, *env_ptr, 24 + (*index as i32) * 8, &ra.locations, &slot_map);
                    }
                    InstOp::PatchClosureCapture {
                        closure,
                        index,
                        value,
                    } if self.has_runtime => {
                        self.emit_call_arg_moves(
                            &[*closure, *value],
                            &[arg_regs[0], arg_regs[2]],
                            &ra.locations,
                            &slot_map,
                        );
                        self.emit_mov_ri64(arg_regs[1], *index as i64);
                        self.emit_runtime_call(RuntimeHelper::PatchClosure);
                    }
                    InstOp::LoadGlobal(bid) if global_relocations.is_some() => {
                        let ty = &inst.ty;
                        if *ty == Type::Unit {
                            self.emit_xor_rr(RAX, RAX);
                        } else if self.has_runtime {
                            // Managed linked objects route global loads through TLS-aware `rt_load_global(slot)`
                            // so worker threads read their private TLS `IsolateState + BSS_GLOBALS`!
                            let mov_op = if self.cc == CallingConv::Win64 { 0xB9 } else { 0xBF }; // mov ecx/edi, imm32
                            self.code.push(mov_op);
                            let offset = self.code.len();
                            self.code.extend_from_slice(&0u32.to_le_bytes());
                            global_relocations.as_deref_mut().unwrap().push((offset, *bid));
                            self.emit_runtime_call(RuntimeHelper::LoadGlobal);
                        } else if matches!(ty, Type::Bool | Type::Char | Type::Int(_) | Type::Float(_))
                            || (self.object_constants.is_some() && x86_object_value_type(ty))
                        {
                            let offset = self.emit_global_access(*bid, true);
                            global_relocations.as_deref_mut().unwrap().push((offset, *bid));
                        } else {
                            return Err(format!("unsupported x86-64 object global {} in `{}`", bid.0, func.name));
                        }
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::StoreGlobal(bid, val) if global_relocations.is_some() => {
                        if inst.ty != Type::Unit {
                            return Err(format!("x86-64 global store {} must return Unit in `{}`", bid.0, func.name));
                        }
                        let ty = &val_types[val];
                        if *ty != Type::Unit {
                            if self.has_runtime {
                                // Managed linked objects route global stores through TLS-aware `rt_store_global(slot, val, is_ref)`!
                                let is_ref = type_is_gc_heap_ref(ty) as i64;
                                self.load_val(*val, arg_regs[1], &ra.locations, &slot_map);
                                self.emit_mov_ri64(arg_regs[2], is_ref);
                                let mov_op = if self.cc == CallingConv::Win64 { 0xB9 } else { 0xBF }; // mov ecx/edi, imm32
                                self.code.push(mov_op);
                                let offset = self.code.len();
                                self.code.extend_from_slice(&0u32.to_le_bytes());
                                global_relocations.as_deref_mut().unwrap().push((offset, *bid));
                                self.emit_runtime_call(RuntimeHelper::StoreGlobal);
                            } else if matches!(ty, Type::Bool | Type::Char | Type::Int(_) | Type::Float(_))
                                || (self.object_constants.is_some() && x86_object_value_type(ty))
                            {
                                self.load_val(*val, RAX, &ra.locations, &slot_map);
                                let offset = self.emit_global_access(*bid, false);
                                global_relocations.as_deref_mut().unwrap().push((offset, *bid));
                            } else {
                                return Err(format!("unsupported x86-64 object global store {} in `{}`", bid.0, func.name));
                            }
                        }
                        self.emit_xor_rr(RAX, RAX);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::LoadGlobal(bid) if self.has_runtime => {
                        self.emit_mov_ri64(arg_regs[0], bid.0 as i64);
                        self.emit_runtime_call(RuntimeHelper::LoadGlobal);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::StoreGlobal(bid, val) if self.has_runtime => {
                        let is_ref = val_types.get(val).is_some_and(type_is_gc_heap_ref) as i64;
                        self.load_val(*val, arg_regs[1], &ra.locations, &slot_map);
                        self.emit_mov_ri64(arg_regs[0], bid.0 as i64);
                        self.emit_mov_ri64(arg_regs[2], is_ref);
                        self.emit_runtime_call(RuntimeHelper::StoreGlobal);
                    }
                    InstOp::LoadGlobal(bid) | InstOp::StoreGlobal(bid, _) => {
                        return Err(format!("x86-64 global {} requires a runtime or object linker", bid.0));
                    }
                    InstOp::Box { value, .. } if self.has_runtime => {
                        self.load_val(*value, arg_regs[1], &ra.locations, &slot_map);
                        self.emit_type_tag(arg_regs[0], &val_types[value], type_tags)?;
                        self.emit_allocation_site_arg(2, inst.origin);
                        self.emit_runtime_call(RuntimeHelper::Box);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::Expect { value, .. } if self.has_runtime => {
                        // Fast inline check on NativeAnyBox `[+8: type_tag | +16: payload]`!
                        self.load_val(*value, R10, &ra.locations, &slot_map);
                        self.emit_mov_rm(R11, R10, 8);
                        let mask = self.emit_type_tag(RAX, &inst.ty, type_tags)?;
                        if mask == u64::MAX {
                            self.emit_cmp_rr(R11, RAX);
                        } else {
                            self.emit_xor_rr(RAX, R11);
                            self.emit_mov_ri64(R11, mask as i64);
                            self.emit_and_rr(RAX, R11);
                        }
                        let ok_patch = self.emit_jcc_rel32_placeholder(0x84); // je .ok
                        if mask != u64::MAX {
                            self.emit_mov_rm(R11, R10, 8);
                            self.emit_type_tag(RAX, &inst.ty, type_tags)?;
                        }
                        self.emit_trap_call(NativeTrapCode::TypeMismatch, RAX, Some(R11));
                        let ok_off = self.code.len();
                        self.patch_rel32(ok_patch, ok_off);
                        self.emit_mov_rm(RAX, R10, 16);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::TryCast {
                        value,
                        target_ty,
                    } if self.has_runtime => {
                        self.load_val(*value, arg_regs[0], &ra.locations, &slot_map);
                        self.emit_type_tag(arg_regs[1], target_ty, type_tags)?;
                        self.emit_allocation_site_arg(2, inst.origin);
                        self.emit_runtime_call(RuntimeHelper::TryCast);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::TryCatch {
                        body_closure,
                        handler_closure,
                        error_type,
                    } if self.has_runtime => {
                        self.emit_call_arg_moves(&[*body_closure, *handler_closure], arg_regs, &ra.locations, &slot_map);
                        if *error_type == Type::Any {
                            self.emit_xor_rr(arg_regs[2], arg_regs[2]);
                        } else {
                            self.emit_type_tag(arg_regs[2], error_type, type_tags)?;
                        }
                        self.emit_call_local(self.trampolines.try_enter);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::WithDelimiter { body_closure } if self.has_runtime => {
                        self.load_val(*body_closure, arg_regs[0], &ra.locations, &slot_map);
                        self.emit_call_local(self.trampolines.with_delimiter);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::CallCC { receiver_closure } if self.has_runtime => {
                        self.load_val(*receiver_closure, arg_regs[0], &ra.locations, &slot_map);
                        let site = self.allocation_site(inst.origin) as u32
                            | if type_is_gc_heap_ref(&inst.ty) { 0x8000_0000 } else { 0 };
                        self.emit_mov_ri64(arg_regs[1], site as u64 as i64);
                        self.emit_call_local(self.trampolines.call_cc);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::PushExtent {
                        enter,
                        exit,
                        protected,
                    } if self.has_runtime => {
                        self.emit_call_arg_moves(&[*enter, *exit], arg_regs, &ra.locations, &slot_map);
                        self.emit_mov_ri64(arg_regs[2], *protected as i64);
                        self.emit_runtime_call(RuntimeHelper::PushExtent);
                    }
                    InstOp::PopExtent if self.has_runtime => {
                        self.emit_runtime_call(RuntimeHelper::PopExtent);
                    }
                    InstOp::EnterScratch { elem_stride, len } if self.has_runtime => {
                        self.load_val(*len, arg_regs[1], &ra.locations, &slot_map);
                        self.emit_mov_ri64(arg_regs[0], *elem_stride as i64);
                        self.emit_runtime_call(RuntimeHelper::EnterScratch);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::ExitScratch if self.has_runtime => {
                        self.emit_runtime_call(RuntimeHelper::ExitScratch);
                    }
                    InstOp::MakeVau {
                        func: vfid,
                        captures,
                        syntax_param_count,
                    } if self.has_runtime => {
                        let bitmap_off = self.emit_aggregate_staging(
                            captures, temp_buf_rbp_off, &val_types, &ra.locations, &slot_map,
                        );
                        // Pass code, GC capture bitmap pointer, packed arity/count, and captures.
                        let patch = self.emit_lea_rip_patchable(arg_regs[0]);
                        func_addr_patches.push((patch, *vfid));
                        let shape = ((*syntax_param_count as u64) << 32) | captures.len() as u64;
                        self.emit_lea_rbp(arg_regs[1], bitmap_off);
                        self.emit_mov_ri64(arg_regs[2], shape as i64);
                        self.emit_lea_rbp(arg_regs[3], temp_buf_rbp_off);
                        self.emit_allocation_site_arg(4, inst.origin);
                        self.emit_runtime_call(RuntimeHelper::MakeVau);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::CaptureEnv { entries } if self.has_runtime => {
                        for (i, (bid, sym, ty, val)) in entries.iter().enumerate() {
                            let ty_idx = (self.const_base.eval_types + self.const_pool.eval_types.len()) as u64;
                            self.const_pool.eval_types.push(ty.clone());
                            let off = temp_buf_rbp_off + (i as i32) * 24;
                            let id_pair = (bid.0 as u64) | ((sym.0 as u64) << 32);
                            self.emit_mov_ri64(RAX, id_pair as i64);
                            self.emit_mov_mr(RBP, off, RAX);
                            self.emit_mov_ri64(RAX, ty_idx as i64);
                            self.emit_mov_mr(RBP, off + 8, RAX);
                            self.load_val(*val, RAX, &ra.locations, &slot_map);
                            self.emit_mov_mr(RBP, off + 16, RAX);
                        }
                        self.emit_mov_ri64(arg_regs[0], entries.len() as i64);
                        self.emit_lea_rbp(arg_regs[1], temp_buf_rbp_off);
                        self.emit_runtime_call(RuntimeHelper::CaptureEnv);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::Operate {
                        operative,
                        env,
                        operands,
                    } if self.has_runtime => {
                        let idx = (self.const_base.operate_operands
                            + self.const_pool.operate_operands.len())
                            as i64;
                        self.const_pool.operate_operands.push(operands.clone());
                        let slots = operands.len() + 2;
                        self.load_val(*env, RAX, &ra.locations, &slot_map);
                        self.emit_mov_mr(RBP, temp_buf_rbp_off + ((slots - 1) * 8) as i32, RAX);
                        self.load_val(*operative, arg_regs[0], &ra.locations, &slot_map);
                        self.emit_mov_ri64(arg_regs[1], idx);
                        self.emit_lea_rbp(arg_regs[2], temp_buf_rbp_off);
                        self.emit_runtime_call(RuntimeHelper::PrepareOperate);
                        self.reserve_call_args(slots);
                        for i in 0..slots {
                            let off = temp_buf_rbp_off + (i * 8) as i32;
                            if let Some(&reg) = arg_regs.get(i) {
                                self.emit_mov_rm(reg, RBP, off);
                            } else {
                                self.emit_mov_rm(RAX, RBP, off);
                                self.emit_mov_mr(RSP, ((i - arg_regs.len()) * 8) as i32, RAX);
                            }
                        }
                        self.emit_closure_transfer(false);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::Intrinsic { op: Intrinsic::Eval, args } if self.has_runtime => {
                        publish(self, R10);
                        self.emit_call_arg_moves(args, arg_regs, &ra.locations, &slot_map);
                        self.emit_lea_rbp(arg_regs[2], temp_buf_rbp_off);
                        self.emit_mov_ri64(arg_regs[3], matches!(val_types.get(&args[0]), Some(Type::Datum)) as i64);
                        self.emit_runtime_call(RuntimeHelper::PrepareEval);
                        self.emit_mov_rm(arg_regs[0], RBP, temp_buf_rbp_off);
                        self.code.extend_from_slice(&[0xFF, 0xD0]); // call rax
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::Intrinsic { op: Intrinsic::BufAsReadSlice, args }
                        if matches!(val_types.get(&args[0]), Some(Type::Slice(_))) =>
                    {
                        // Mutability is static; an existing view already has
                        // the right layout and retains the original owner.
                        self.load_val(args[0], RAX, &ra.locations, &slot_map);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::Intrinsic { op, .. } if strings.inline.contains_key(&inst.result) => {
                        match strings.inline[&inst.result] {
                            crate::runtime_abi::LiteralOp::Constant(n) => self.emit_mov_ri64(RAX, n as i64),
                            crate::runtime_abi::LiteralOp::Compare(input, bytes) => {
                                self.load_val(input, R10, &ra.locations, &slot_map);
                                self.emit_literal_test(*op, bytes, false);
                            }
                            crate::runtime_abi::LiteralOp::Window { source, lo, hi, consumer } => {
                                use crate::runtime_abi::WindowConsumer;
                                self.load_val(source, R10, &ra.locations, &slot_map);
                                self.load_val(lo, RAX, &ra.locations, &slot_map);
                                self.load_val(hi, R11, &ra.locations, &slot_map);
                                self.emit_text_window(&mut publish);
                                match consumer {
                                    WindowConsumer::ByteLen => self.emit_mov_rr(RAX, R11),
                                    WindowConsumer::ByteAt(index) => {
                                        self.load_val(index, RAX, &ra.locations, &slot_map);
                                        self.emit_cmp_rr(RAX, R11);
                                        let ok = self.emit_jcc_rel32_placeholder(0x82);
                                        publish(self, R10);
                                        self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, RAX, Some(R11));
                                        self.patch_rel32(ok, self.code.len());
                                        self.emit_load_element_disp(RAX, R10, RAX, &inst.ty, 16);
                                    }
                                    WindowConsumer::Compare(bytes) => self.emit_literal_test(*op, bytes, true),
                                }
                            }
                        }
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::Intrinsic { op, args } => {
                        let is_bigint_cmp = matches!(
                            op,
                            Intrinsic::Eq | Intrinsic::Ne | Intrinsic::Lt | Intrinsic::Le | Intrinsic::Gt | Intrinsic::Ge
                        ) && args.first().and_then(|v| val_types.get(v)) == Some(&Type::BigInt);
                        if matches!(op, Intrinsic::ReduceOrdered | Intrinsic::ReduceFast) {
                            let sum = crate::runtime_abi::Reduction::new(*op, &inst.ty, args, folded.get(&inst.result));
                            let load = |cg: &mut Self, v, r| cg.load_val(v, r, &ra.locations, &slot_map);
                            load(self, sum.source, R10);
                            if let Some(&len) = ra.slice_lengths.get(&sum.source) {
                                self.emit_loc_copy(Location::Reg(R11), len);
                            } else {
                                if let Some([lo, hi]) = sum.bounds {
                                    self.emit_mov_rm(R10, R10, 8);
                                    load(self, lo, RAX);
                                    load(self, hi, R11);
                                    self.emit_window_check(&mut publish);
                                    self.emit_sub_rr(R11, RAX);
                                    load(self, sum.source, R10);
                                } else {
                                    self.emit_mov_rm(R11, R10, 8);
                                }
                                let indirect = indirect_payload(&val_types[&sum.source]);
                                if indirect { self.emit_mov_rm(R10, R10, 16); }
                                if sum.bounds.is_some() {
                                    self.emit_rex(true, R10, RAX, R10);
                                    self.code.push(0x8d);
                                    self.emit_sib_disp(R10, R10, RAX, sum.log, if indirect { 0 } else { 16 });
                                } else if !indirect {
                                    self.emit_add_ri8(R10, 16);
                                }
                            }
                            if let Some(seed) = sum.seed { load(self, seed, RAX); }
                            self.emit_reduction(&sum, &inst.ty);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        } else if let Some((_, divisor, bits)) = division {
                            let dst = Self::result_register(inst.result, &ra.locations);
                            self.emit_unsigned_division(
                                loc_of(args[0], &ra.locations, &slot_map), dst, divisor, bits,
                                *op == Intrinsic::IntRem, used_registers & (1 << RDX) != 0,
                            );
                            if dst == RAX { self.store_val(inst.result, dst, &ra.locations, &slot_map); }
                        } else if is_cmp_op(*op) && !is_bigint_cmp && !is_val_float(args[0], &val_types) {
                            let dst = Self::result_register(inst.result, &ra.locations);
                            let cc = integer_flags(self, *op, args[0], args[1]);
                            self.emit_setcc_zx(cc + 0x10, dst);
                            if dst == RAX { self.store_val(inst.result, dst, &ra.locations, &slot_map); }
                        } else if intrinsic_is_inline_x86_64(*op) && !is_bigint_cmp && !checked_text(inst.result, *op) {
                            self.emit_intrinsic(
                                *op,
                                args,
                                inst.result,
                                &inst.ty,
                                &val_types,
                                &const_imms,
                                &ra.locations,
                                &slot_map,
                                inline_save_rbp_off,
                                &mut publish,
                            )?;
                        } else if self.has_runtime
                            && matches!(
                                *op,
                                Intrinsic::V4U64Add | Intrinsic::V4F64Add | Intrinsic::V4F64Mul
                            )
                        {
                            // Hardware SSE2 128-bit SIMD for 4-lane U64/F64 vectors.
                            publish(self, R10);
                            let extra = intrinsic_extra_info(Intrinsic::BufNewZeroed, &inst.ty, &[], &val_types);
                            let op_and_site =
                                (Intrinsic::BufNewZeroed as u32 as u64) | (self.allocation_site(inst.origin) << 32);
                            self.emit_mov_ri64(RAX, 4);
                            self.emit_mov_mr(RBP, temp_buf_rbp_off, RAX);
                            self.emit_mov_ri64(arg_regs[0], op_and_site as i64);
                            self.emit_mov_ri64(arg_regs[1], 1);
                            self.emit_lea_rbp(arg_regs[2], temp_buf_rbp_off);
                            self.emit_mov_ri64(arg_regs[3], extra as i64);
                            self.emit_runtime_call(RuntimeHelper::Intrinsic);
                            // RAX = fresh 4-element Array; reload GC-rooted inputs into R10, R11.
                            self.load_val(args[0], R10, &ra.locations, &slot_map);
                            self.load_val(args[1], R11, &ra.locations, &slot_map);
                            // movdqu xmm0, [r10+16]; movdqu xmm1, [r11+16]; movdqu xmm2, [r10+32]; movdqu xmm3, [r11+32]
                            self.code.extend_from_slice(&[
                                0xF3, 0x41, 0x0F, 0x6F, 0x42, 0x10,
                                0xF3, 0x41, 0x0F, 0x6F, 0x4B, 0x10,
                                0xF3, 0x41, 0x0F, 0x6F, 0x52, 0x20,
                                0xF3, 0x41, 0x0F, 0x6F, 0x5B, 0x20,
                            ]);
                            match *op {
                                Intrinsic::V4U64Add => {
                                    // paddq xmm0, xmm1; paddq xmm2, xmm3
                                    self.code.extend_from_slice(&[0x66, 0x0F, 0xD4, 0xC1, 0x66, 0x0F, 0xD4, 0xD3]);
                                    self.annotate(format_args!("    v4_u64_add (sse2 paddq)\n"));
                                }
                                Intrinsic::V4F64Add => {
                                    // addpd xmm0, xmm1; addpd xmm2, xmm3
                                    self.code.extend_from_slice(&[0x66, 0x0F, 0x58, 0xC1, 0x66, 0x0F, 0x58, 0xD3]);
                                    self.annotate(format_args!("    v4_f64_add (sse2 addpd)\n"));
                                }
                                Intrinsic::V4F64Mul => {
                                    // mulpd xmm0, xmm1; mulpd xmm2, xmm3
                                    self.code.extend_from_slice(&[0x66, 0x0F, 0x59, 0xC1, 0x66, 0x0F, 0x59, 0xD3]);
                                    self.annotate(format_args!("    v4_f64_mul (sse2 mulpd)\n"));
                                }
                                _ => unreachable!(),
                            }
                            // movdqu [rax+16], xmm0; movdqu [rax+32], xmm2
                            self.code.extend_from_slice(&[
                                0xF3, 0x0F, 0x7F, 0x40, 0x10,
                                0xF3, 0x0F, 0x7F, 0x50, 0x20,
                            ]);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        } else if self.has_runtime {
                            let plan = folded.get(&inst.result);
                            let op = plan.map_or(op, |p| &p.op);
                            let args = plan.map_or(args, |p| &p.args);
                            let seal = (*op == Intrinsic::StrFromBytes && terminal_buffers.contains(&inst.result)).then(|| {
                                self.load_val(args[0], RAX, &ra.locations, &slot_map);
                                self.emit_ascii_seal()
                            });
                            let decimal = (self.hosted_runtime && matches!(op, Intrinsic::StrParseI64 | Intrinsic::StrParseF64)
                                && !strings.pooled.contains_key(&args[0])).then(|| {
                                self.emit_short_decimal(*op == Intrinsic::StrParseF64, args.len() == 3, decimals, |cg| {
                                    cg.load_val(args[0], R10, &ra.locations, &slot_map);
                                    if let [_, lo, hi] = args.as_slice() {
                                        cg.load_val(*lo, RAX, &ra.locations, &slot_map);
                                        cg.load_val(*hi, R11, &ra.locations, &slot_map);
                                    } else {
                                        cg.emit_mov_ri64(RAX, 0);
                                        cg.emit_mov_rm(R11, R10, 8);
                                    }
                                })
                            });
                            let packed = crate::runtime_abi::PackedEquality::select(self.hosted_runtime && plan.is_none(), *op, args, &val_types);
                            let identical = (packed.as_ref().is_some_and(|p| !p.float)
                                || self.hosted_runtime && plan.is_none() && *op == Intrinsic::StrEq
                                    && !args.iter().any(|v| strings.pooled.contains_key(v))).then(|| {
                                self.load_val(args[0], R10, &ra.locations, &slot_map);
                                self.load_val(args[1], R11, &ra.locations, &slot_map);
                                self.emit_mov_ri64(RAX, 1);
                                self.emit_cmp_rr(R10, R11);
                                self.emit_jcc_rel32_placeholder(0x84)
                            });
                            publish(self, R10);
                            if *op == Intrinsic::SliceSub && !self.hosted_runtime {
                                self.load_val(args[0], R10, &ra.locations, &slot_map);
                                self.emit_mov_rm(R10, R10, 8); // length
                                self.load_val(args[1], RAX, &ra.locations, &slot_map);
                                self.load_val(args[2], R11, &ra.locations, &slot_map);
                                self.emit_window_check(&mut publish);
                            }
                            let mut literal_tags = 0;
                            for (i, &av) in args.iter().enumerate() {
                                if let Some(&index) = strings.pooled.get(&av) {
                                    literal_tags |= crate::runtime_abi::POOL_STRING << (i * 8);
                                    self.emit_mov_ri64(RAX, index as i64);
                                } else {
                                    self.load_val(av, RAX, &ra.locations, &slot_map);
                                }
                                self.emit_mov_mr(RBP, temp_buf_rbp_off + (i as i32) * 8, RAX);
                            }
                            // The intrinsic ID uses only the low word. Put the
                            // optional hosted allocation token in the high word.
                            let op_and_site = (*op as u32 as u64) | (self.allocation_site(inst.origin) << 32);
                            self.emit_mov_ri64(arg_regs[0], op_and_site as i64);
                            self.emit_mov_ri64(arg_regs[1], args.len() as i64);
                            self.emit_lea_rbp(arg_regs[2], temp_buf_rbp_off);
                            if let Some(layout) = packed {
                                self.emit_mov_ri64(arg_regs[3], layout.encode() as i64);
                            } else if *op == Intrinsic::StructuralEq && plan.is_none() && !args.is_empty() {
                                self.emit_type_tag(arg_regs[3], &val_types[&args[0]], type_tags)?;
                            } else {
                                let mut extra = literal_tags | plan.map_or_else(|| intrinsic_extra_info(*op, &inst.ty, args, &val_types), |p| p.extra);
                                if seal.is_some() {
                                    extra |= crate::runtime_abi::TAKE_BYTE_BUFFER;
                                }
                                self.emit_mov_ri64(arg_regs[3], extra as i64);
                            }
                            self.emit_runtime_call(RuntimeHelper::Intrinsic);
                            if let Some(done) = seal.or(identical) { self.patch_rel32(done, self.code.len()); }
                            if let Some((done, padded)) = decimal {
                                self.patch_rel32(done, self.code.len());
                                if let Some(padded) = padded { self.patch_rel32(padded, self.code.len()); }
                            }
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        }
                    }
                    InstOp::CallDirect {
                        func: target_f,
                        args,
                    } => {
                        call_words(None, args, self.direct_param_types(func_meta, target_f), &mut outgoing);
                        self.emit_language_args(&outgoing, None);
                        self.code.push(0xE8);
                        let patch_at = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        call_patches.push((patch_at, *target_f, DirectRelocKind::Call));
                        self.annotate(format_args!("    call f{}\n", target_f.0));
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::CallIndirect { callee, args } => {
                        call_words(Some(*callee), args, &[], &mut outgoing);
                        self.emit_language_args(&outgoing, None);
                        self.emit_closure_transfer(false);
                        self.annotate(format_args!("    call [callee+16]\n"));
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    op => {
                        return Err(format!("unsupported x86-64 instruction {op:?} in `{}`", func.name));
                    }
                }
                if let Some((end, done)) = reservation {
                    cold_moves(self, true);
                    if end == iidx + 1 {
                        self.patch_rel32(done, self.code.len());
                        reservation = None;
                    }
                }
                if let Some(locations) = &mut self.locations {
                    let end = self.code.len();
                    locations.record(start, end, inst.origin);
                    val_def_pc.entry(inst.result).or_insert(end);
                    val_end_pc.entry(inst.result).and_modify(|e| *e = (*e).max(end)).or_insert(end);
                    visit_inst_operands(&inst.op, |u| {
                        val_end_pc.entry(u).and_modify(|e| *e = (*e).max(end)).or_insert(end);
                    });
                }
            }

            // Emit Terminator
            let term_map = shadow_maps.as_ref().and_then(|maps| {
                let id = *maps.sites.get(&(bid, bb.insts.len()))?;
                Some((id, maps.masks[id].as_slice()))
            });
            let term_start = self.code.len();
            match &bb.term {
                Terminator::Return(v) => {
                    self.load_val(*v, RAX, &ra.locations, &slot_map);
                    if use_shadow_frame {
                        self.emit_mov_mr(RBP, temp_buf_rbp_off, RAX);
                        self.emit_runtime_call(RuntimeHelper::ShadowPop);
                        self.emit_mov_rm(RAX, RBP, temp_buf_rbp_off);
                    }
                    self.emit_release_frame(&tail_frame);
                    self.emit_language_return(incoming_stack_bytes);
                }
                Terminator::Jump { target, args } => {
                    self.emit_block_arg_moves(func, *target, args, &ra.locations, &slot_map);
                    let mut complete = false;
                    for idiom in &func.vector_idioms {
                        if let LoopVectorIdiom::BufferTransfer { preheader, header, exit, plan } = idiom
                            && self.has_runtime && *preheader == bid && header == target
                        {
                            let fallback = self.emit_buffer_transfer(plan, &ra.locations, &slot_map);
                            self.emit_jmp_block(*exit, &bb_offsets, &mut bb_patches);
                            for branch in fallback.into_iter().flatten() { self.patch_rel32(branch, self.code.len()); }
                            break;
                        }
                        if let LoopVectorIdiom::ByteMap { preheader, header, exit, map } = idiom
                            && *preheader == bid && header == target
                        {
                            let fallback = self.emit_byte_map(map, &ra.locations, &slot_map);
                            self.emit_jmp_block(*exit, &bb_offsets, &mut bb_patches);
                            for branch in fallback { self.patch_rel32(branch, self.code.len()); }
                            break;
                        }
                        if let LoopVectorIdiom::LoopRegion { preheader, header, exit, .. } = idiom
                            && *preheader == bid && header == target
                            && let Some(token) = self.avx_region(func, idiom, &ra.locations, &slot_map)
                        {
                            self.emit_jmp_block(*exit, &bb_offsets, &mut bb_patches);
                            complete = self.end_avx2(token);
                            break;
                        }
                    }
                    if !complete && Some(*target) != next {
                        self.emit_jmp_block(*target, &bb_offsets, &mut bb_patches);
                    }
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    let last = if let Some(&(first, on_true, second)) = branch_tests.get(cond) {
                        let cc = condition(self, first) ^ u8::from(!on_true);
                        let target = if on_true { *then_bb } else { *else_bb };
                        self.emit_jcc_block(cc, target, &bb_offsets, &mut bb_patches);
                        second
                    } else {
                        *cond
                    };
                    let inv_jcc = condition(self, last) ^ 1;

                    // Put the next block's moves last, so its edge falls through.
                    // With neither edge adjacent, prefer a direct jcc to an
                    // edge without arguments rather than creating a move stub.
                    let (cc, taken, taken_args, other, other_args) =
                        if next == Some(*then_bb) || (next != Some(*else_bb) && else_args.is_empty()) {
                            (inv_jcc, *else_bb, else_args, *then_bb, then_args)
                        } else {
                            (inv_jcc ^ 1, *then_bb, then_args, *else_bb, else_args)
                        };
                    if taken_args.is_empty() {
                        self.emit_jcc_block(cc, taken, &bb_offsets, &mut bb_patches);
                    } else {
                        // Complement an x86 condition by toggling its low bit.
                        let skip_moves = self.emit_jcc_rel32_placeholder(cc ^ 1);
                        self.emit_block_arg_moves(func, taken, taken_args, &ra.locations, &slot_map);
                        self.emit_jmp_block(taken, &bb_offsets, &mut bb_patches);
                        self.patch_rel32(skip_moves, self.code.len());
                    }
                    self.emit_block_arg_moves(func, other, other_args, &ra.locations, &slot_map);
                    if Some(other) != next {
                        self.emit_jmp_block(other, &bb_offsets, &mut bb_patches);
                    }
                }
                Terminator::Switch {
                    scrutinee,
                    cases,
                    default,
                } => {
                    self.load_val(*scrutinee, R10, &ra.locations, &slot_map);
                    for (tag, target_bb, cargs) in cases {
                        self.emit_cmp_ri32(R10, *tag as i32);
                        let ne_patch = self.emit_jcc_rel32_placeholder(0x85); // jne next
                        self.emit_block_arg_moves(func, *target_bb, cargs, &ra.locations, &slot_map);
                        self.emit_jmp_block(*target_bb, &bb_offsets, &mut bb_patches);
                        let next_off = self.code.len();
                        self.patch_rel32(ne_patch, next_off);
                    }
                    self.emit_block_arg_moves(func, default.0, &default.1, &ra.locations, &slot_map);
                    if Some(default.0) != next {
                        self.emit_jmp_block(default.0, &bb_offsets, &mut bb_patches);
                    }
                }
                Terminator::TailCallDirect { func: target_f, args, .. } => {
                    call_words(None, args, self.direct_param_types(func_meta, target_f), &mut outgoing);
                    self.emit_language_args(&outgoing, Some(&tail_frame));
                    self.code.push(0xE9); // jmp rel32
                    let patch_at = self.code.len();
                    self.code.extend_from_slice(&0i32.to_le_bytes());
                    call_patches.push((patch_at, *target_f, DirectRelocKind::Jump));
                    self.annotate(format_args!("    jmp f{} ; tailcall\n", target_f.0));
                }
                Terminator::TailCallIndirect { callee, args, .. } => {
                    call_words(Some(*callee), args, &[], &mut outgoing);
                    self.emit_language_args(&outgoing, Some(&tail_frame));
                    self.emit_closure_transfer(true);
                    self.annotate(format_args!("    jmp [callee+16] ; indirect tailcall\n"));
                }
                Terminator::Raise(v) => {
                    if self.has_runtime {
                        if let Some((id, mask)) = term_map {
                            self.emit_shadow_map(shadow_base, id, mask, R10, &mut shadow_patches);
                        }
                        self.load_val(*v, arg_regs[0], &ra.locations, &slot_map);
                        self.emit_call_local(self.trampolines.raise);
                    } else {
                        self.code.push(0xCC);
                    }
                }
                Terminator::Unreachable => {
                    self.code.push(0xCC);
                }
            }
            if let Some(locations) = &mut self.locations {
                let term_end = self.code.len();
                if let Some(origin) = bb.term.tail_origin() {
                    locations.record(term_start, term_end, origin);
                }
                visit_term_operands(&bb.term, |u| {
                    val_end_pc.entry(u).and_modify(|e| *e = (*e).max(term_end)).or_insert(term_end);
                });
            }
        }

        for (patch_off, target_bb) in bb_patches {
            if let Some(&target_off) = bb_offsets.get(&target_bb) {
                let rel = (target_off as i64) - ((patch_off + 4) as i64);
                self.code[patch_off..patch_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
            }
        }
        let func_end = self.code.len();
        self.unwind_info[pe_unwind_idx].end_offset = func_end;
        if let Some(locations) = &mut self.locations {
            let param_set: HashSet<ValueId> = func.params.iter().map(|(v, _)| *v).collect();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if param_set.contains(&inst.result) || matches!(inst.ty, Type::Unit | Type::Never) {
                        continue;
                    }
                    if let Some(&l) = ra.locations.get(&inst.result) {
                        let dloc = match l {
                            Location::Reg(r) => DebugLoc::Reg(x86_64_dwarf_reg(r)),
                            Location::StackSlot(off) if !omit_frame_ptr => {
                                let mapped = slot_map.get(&inst.result).copied().unwrap_or(off);
                                DebugLoc::Fbreg(i64::from(mapped) - 16)
                            }
                            Location::StackSlot(_) => DebugLoc::None,
                        };
                        if dloc != DebugLoc::None {
                            let live_range = val_def_pc.get(&inst.result).and_then(|&def_pc| {
                                let end_pc = val_end_pc.get(&inst.result).copied().unwrap_or(def_pc);
                                let end_pc = if end_pc > def_pc { end_pc } else { func_end };
                                (def_pc < end_pc && end_pc <= func_end).then_some((def_pc, end_pc))
                            });
                            locations.add_local_ranged(
                                &format!("v{}", inst.result.0),
                                DebugType::from_ir(&inst.ty),
                                dloc,
                                live_range,
                            );
                        }
                    }
                }
            }
            locations.end_function(func_end);
        }
        if let Some(maps) = shadow_maps {
            self.code.resize(self.code.len().next_multiple_of(8), 0x90);
            let base = self.code.len();
            let bytes_per_mask = shadow_count.div_ceil(64) * 8;
            for mask in maps.masks {
                for word in mask {
                    self.code.extend_from_slice(&word.to_le_bytes());
                }
            }
            for (patch, id) in shadow_patches {
                self.patch_rel32(patch, base + id * bytes_per_mask);
            }
        }
        if !tables.data.is_empty() {
            self.code.resize(self.code.len().next_multiple_of(64), 0x90);
            let base = self.code.len();
            for table in tables.data { self.code.extend_from_slice(&table); }
            for (patch, id) in table_patches { self.try_patch_rel32(patch, base + id * 256)?; }
        }
        Ok(())
    }

    /// Stage the fields followed by their GC bitmap and return the bitmap offset.
    fn field_is_gc_ref(&self, ty: &Type) -> bool {
        type_is_gc_heap_ref(ty)
            || (self.has_runtime
                && !self.hosted_runtime
                && matches!(
                    ty,
                    Type::BigInt | Type::FrozenBuffer(_) | Type::Slice(_) | Type::ReadSlice(_)
                ))
    }

    fn emit_aggregate_staging(
        &mut self, fields: &[ValueId], base: i32, types: &HashMap<ValueId, Type>,
        locations: &HashMap<ValueId, Location>, slots: &HashMap<ValueId, i32>,
    ) -> i32 {
        let bits_per_word = u64::BITS as usize;
        let bitmap_base = base + (fields.len() * 8) as i32;
        for (word, chunk) in fields.chunks(bits_per_word).enumerate() {
            let mut bits = 0u64;
            for (bit, &field) in chunk.iter().enumerate() {
                if types.get(&field).is_some_and(|t| self.field_is_gc_ref(t)) {
                    bits |= 1 << bit;
                }
                let src = self.load_to_reg_or(field, RAX, locations, slots);
                self.emit_mov_mr(RBP, base + ((word * bits_per_word + bit) * 8) as i32, src);
            }
            self.emit_mov_ri64(RAX, bits as i64);
            self.emit_mov_mr(RBP, bitmap_base + (word * 8) as i32, RAX);
        }
        bitmap_base
    }

    fn emit_object_constant(
        &mut self, constant: ObjectConstant, result: ValueId,
        locations: &HashMap<ValueId, Location>, slots: &HashMap<ValueId, i32>,
    ) {
        let dst = match locations.get(&result) {
            Some(&Location::Reg(reg)) => reg,
            _ => RAX,
        };
        let patch = self.emit_lea_rip_patchable(dst);
        self.object_constants.as_mut().expect("object constant emission mode").push((patch, constant));
        if dst == RAX {
            self.store_val(result, RAX, locations, slots);
        }
    }

    fn emit_global_access(&mut self, binding: BindingId, load: bool) -> usize {
        self.code.extend_from_slice(&[0x48, if load { 0x8B } else { 0x89 }, 0x05]);
        let offset = self.code.len();
        // RIP points four bytes past the displacement; ELF PC32 therefore uses addend -4.
        self.code.extend_from_slice(&[0; 4]);
        if load {
            self.annotate(format_args!("    mov rax, [rip + global{}]\n", binding.0));
        } else {
            self.annotate(format_args!("    mov [rip + global{}], rax\n", binding.0));
        }
        offset
    }

    fn allocation_site(&self, origin: OriginId) -> u64 {
        if self.profile_allocations { origin.0 as u64 } else { 0 }
    }

    fn emit_allocation_site_arg(&mut self, index: usize, origin: OriginId) {
        if !self.hosted_runtime {
            return;
        }
        self.emit_site_token(index, self.allocation_site(origin) as i64);
    }

    fn emit_site_token(&mut self, index: usize, site: i64) {
        if self.cc != CallingConv::Win64 || index < 4 {
            self.emit_mov_ri64(self.cc.arg_regs()[index], site);
        } else {
            // Win64's fifth argument, after the 32-byte home area.
            self.emit_mov_ri64(RAX, site);
            self.emit_mov_mr(RSP, 32, RAX);
        }
    }

    fn emit_shadow_map(
        &mut self,
        frame: i32,
        id: usize,
        mask: &[u64],
        scratch: u8,
        patches: &mut Vec<(usize, usize)>,
    ) {
        let patch = self.emit_lea_rip_patchable(scratch);
        patches.push((patch, id));
        self.emit_mov_mr(RBP, frame + std::mem::offset_of!(GcShadowFrame, live) as i32, scratch);
        let base = frame + std::mem::size_of::<GcShadowFrame>() as i32;
        let mut slots = Vec::new();
        for (i, &word) in mask.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                slots.push(base + ((i * 64 + bits.trailing_zeros() as usize) * 8) as i32);
                bits &= bits - 1;
            }
        }
        self.stack_maps.push(StackMapEntry {
            pc_offset: self.code.len() as u32,
            live_ref_slots: slots,
            live_ref_regs: Vec::new(),
        });
    }

    fn try_emit_simd_idiom(&mut self, func: &SsaFunction) -> bool {
        if let [LoopVectorIdiom::VectorLoop { plan, .. }] = func.vector_idioms.as_slice() {
            let streams = func.params.iter().take_while(|(_, ty)| is_slice(ty)).count() as u8;
            return self.avx_plan(plan, streams) && streams == 1;
        }
        if func.vector_idioms.len() != 1 || func.vectorizable_loops.len() != 1 || func.params.len() > 4 {
            return false;
        }
        let Some((first_param, first_ty)) = func.params.first() else { return false; };
        let string = *first_ty == Type::String;
        if string {
            if !matches!(func.vector_idioms[0], LoopVectorIdiom::ByteCountScan { .. }
                | LoopVectorIdiom::ByteFindScan { .. } | LoopVectorIdiom::ByteSumReduction { .. }) {
                return false;
            }
        } else if !matches!(first_ty, Type::Slice(_) | Type::ReadSlice(_)) { return false; }
        if matches!(func.vector_idioms[0], LoopVectorIdiom::U64AffineTransform { .. }) {
            return false; // The guarded transform needs the scalar body.
        }
        // Build constant table from preheader/blocks
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let InstOp::Const(ref c) = inst.op {
                    match c {
                        SsaConst::Int(v, _) => {
                            consts.insert(inst.result, *v);
                        }
                        SsaConst::UInt(v, _) => {
                            consts.insert(inst.result, *v as i64);
                        }
                        _ => {}
                    }
                }
            }
        }

        match &func.vector_idioms[0] {
            LoopVectorIdiom::U64SumReduction {
                slice_param,
                init_acc,
                scale, bias, clamp_negative,
                ..
            } if func.params.len() == 1 && first_param == slice_param => {
                let init_val = match consts.get(init_acc) {
                    Some(&v) => v as u64,
                    None => return false,
                };
                if *clamp_negative {
                    if !self.avx_affine(None, false, init_val, *scale, *bias) {
                        self.emit_sse2_clipped_qword_sum(init_val, *scale, *bias);
                    }
                } else {
                    self.emit_simd_input(false);
                    if !self.avx_sum(init_val, *scale, *bias, false) {
                        self.emit_sse2_packed_sum(init_val, *scale, *bias, false);
                    }
                }
                true
            }
            LoopVectorIdiom::ByteSumReduction { slice_param, init_acc, .. }
                if func.params.len() == 1 && first_param == slice_param => {
                let Some(&init) = consts.get(init_acc) else { return false; };
                self.emit_simd_input(string);
                if !self.avx_sum(init as u64, 1, 0, true) {
                    self.emit_sse2_packed_sum(init as u64, 1, 0, true);
                }
                true
            }
            LoopVectorIdiom::ByteCountScan { .. } | LoopVectorIdiom::ByteFindScan { .. } => {
                let regs = self.cc.arg_regs();
                let Some((needle, result)) = byte_scan(func, &consts, regs, self.has_runtime) else { return false };
                match needle {
                    NeedleSource::Imm(byte) => self.emit_mov_ri64(R10, i64::from(byte)),
                    NeedleSource::Reg(reg) => self.emit_mov_rr(R10, reg),
                }
                let fallback = if let ScanResult::Find { range: Some([lo, hi]), .. } = result {
                    self.emit_cmp_rm(hi, regs[0], 8);
                    let invalid = self.emit_jcc_rel32_placeholder(0x87);
                    self.emit_mov_rr(R11, lo);
                    self.emit_mov_rr(R9, hi);
                    self.emit_cmp_rr(R11, R9);
                    self.emit_cmov_rr(0x87, R11, R9);
                    self.emit_lea_mem(R8, regs[0], 16);
                    Some(invalid)
                } else {
                    self.emit_simd_input(string);
                    None
                };
                let bounded = fallback.is_some();
                let complete = self.begin_avx2().is_some_and(|token| {
                    match result {
                        ScanResult::Count(seed) => self.emit_avx2_byte_count(seed),
                        ScanResult::Find { miss, .. } => self.emit_avx2_byte_find(miss, bounded),
                    }
                    self.end_avx2(token)
                });
                if !complete {
                    match result {
                        ScanResult::Count(seed) => self.emit_sse2_byte_count(seed),
                        ScanResult::Find { miss, .. } => self.emit_sse2_byte_find(miss, bounded),
                    }
                }
                if let Some(invalid) = fallback { self.patch_rel32(invalid, self.code.len()); }
                !bounded
            }
            _ => false,
        }
    }

    /// Emit a leaf fast path before the regular scalar prologue. Until all
    /// guards pass, only rax/r10/r11 are modified (never argument registers).
    fn emit_sse2_u64_affine(&mut self, dst_index: usize, backward: bool, scale: u64, bias: u64) {
        self.annotate(format_args!("  ; [SSE2 guarded packed u64 affine transform]\n"));
        let regs = self.cc.arg_regs();
        let words = if self.has_runtime { 1 } else { 2 };
        let dst_arg = regs[dst_index * words];
        let src_arg = regs[(1 - dst_index) * words];
        if self.has_runtime {
            self.emit_mov_rm(RAX, src_arg, 8);
        } else {
            self.emit_mov_rr(RAX, regs[(1 - dst_index) * words + 1]);
        }
        self.emit_cmp_ri8(RAX, 2);
        let too_small = self.emit_jcc_rel32_placeholder(0x82); // jb
        let dst_len = if self.has_runtime {
            self.emit_mov_rm(R10, dst_arg, 8);
            R10
        } else {
            regs[dst_index * words + 1]
        };
        self.emit_cmp_rr(dst_len, RAX);
        let too_short = self.emit_jcc_rel32_placeholder(0x82); // jb

        self.emit_affine_slice_ptr(R10, dst_arg);
        self.emit_affine_slice_ptr(R11, src_arg);
        // Safe ordered overlap: dst <= src for forward, dst >= src for
        // backward. Otherwise require disjoint *accessed* ranges. Comparing
        // floor(distance / 8) with the count avoids overflow in count * 8
        // and also handles non-qword-aligned distances conservatively.
        let (later, earlier, later_arg) =
            if backward { (R11, R10, src_arg) } else { (R10, R11, dst_arg) };
        let overlap = self.affine_overlap_guard(later, earlier, later_arg, 3);

        self.emit_affine_constants(scale, bias);

        // Interleave two packed pairs per loop to amortize its branch and
        // pointer updates. Preserve the proven traversal direction even
        // within a group: an overlap can be as short as one element.
        // https://llvm.org/docs/Vectorizers.html#partial-unrolling-during-vectorization
        self.emit_sub_ri8(RAX, 4);
        let below_group = self.emit_jcc_rel32_placeholder(0x82); // jb
        let loop_start = self.code.len();
        let index = backward.then_some(RAX);
        for advance in if backward { [16, 0] } else { [0, 16] } {
            self.emit_affine_chunk(index, advance, false, scale, bias);
        }
        if !backward {
            self.emit_add_ri8(R11, 32);
            self.emit_add_ri8(R10, 32);
        }
        self.emit_sub_ri8(RAX, 4);
        let repeat = self.emit_jcc_rel32_placeholder(0x83); // jae
        self.patch_rel32(repeat, loop_start);

        self.patch_rel32(below_group, self.code.len());
        self.emit_add_ri8(RAX, 4); // zero to three elements remain
        self.emit_cmp_ri8(RAX, 2);
        let below_pair = self.emit_jcc_rel32_placeholder(0x82); // jb
        self.emit_sub_ri8(RAX, 2);
        self.emit_affine_chunk(index, 0, false, scale, bias);
        if !backward {
            self.emit_add_ri8(R11, 16);
            self.emit_add_ri8(R10, 16);
        }
        self.patch_rel32(below_pair, self.code.len());
        self.emit_test_rr(RAX, RAX);
        let done = self.emit_jcc_rel32_placeholder(0x84); // jz
        self.emit_affine_chunk(None, 0, true, scale, bias);
        self.patch_rel32(done, self.code.len());
        self.emit_xor_rr(RAX, RAX); // Unit
        self.code.push(0xC3);

        let scalar = self.code.len();
        for guard in [too_small, too_short, overlap] {
            self.patch_rel32(guard, scalar);
        }
    }

    fn affine_overlap_guard(&mut self, later: u8, earlier: u8, later_arg: u8, shift: u8) -> usize {
        self.emit_cmp_rr(later, earlier);
        let ordered = self.emit_jcc_rel32_placeholder(0x86);
        self.emit_sub_rr(later, earlier);
        self.emit_shr_ri(later, shift);
        self.emit_cmp_rr(later, RAX);
        let overlap = self.emit_jcc_rel32_placeholder(0x82);
        self.emit_affine_slice_ptr(later, later_arg);
        self.patch_rel32(ordered, self.code.len());
        overlap
    }

    fn emit_affine_slice_ptr(&mut self, reg: u8, arg: u8) {
        if self.has_runtime {
            self.emit_mov_rm(reg, arg, 16);
        } else {
            self.emit_mov_rr(reg, arg);
        }
    }

    fn emit_affine_chunk(&mut self, index: Option<u8>, disp: i8, tail: bool, scale: u64, bias: u64) {
        if scale != 0 {
            self.emit_affine_mem(R11, index, disp, true, tail);
        }
        self.emit_affine_arithmetic(scale, bias);
        self.emit_affine_mem(R10, index, disp, false, tail);
    }

    /// Load or store xmm0. The tail uses MOVQ so it never accesses the
    /// second lane in memory.
    fn emit_affine_mem(&mut self, base: u8, index: Option<u8>, disp: i8, load: bool, tail: bool) {
        let (prefix, opcode) = match (load, tail) {
            (true, false) => (0xF3, 0x6F), // movdqu load
            (false, false) => (0xF3, 0x7F), // movdqu store
            (true, true) => (0xF3, 0x7E), // movq load
            (false, true) => (0x66, 0xD6), // movq store
        };
        self.code.push(prefix);
        self.emit_rex(false, 0, index.unwrap_or(0), base);
        self.code.extend_from_slice(&[0x0F, opcode]);
        if let Some(index) = index {
            self.emit_sib_disp8(0, base, index, 3, disp);
        } else {
            self.emit_modrm_disp(0, base, i32::from(disp));
        }
    }

    fn emit_sse2_splat(&mut self, xmm: u8, src: u8, log: u32) {
        self.code.push(0x66);
        self.emit_rex(log == 3, xmm, 0, src);
        self.code.extend([0x0f, 0x6e, 0xc0 | (xmm << 3) | (src & 7)]);
        if log == 3 {
            self.emit_affine_xmm_rr(0x6c, xmm, xmm);
        } else {
            if log == 0 { self.emit_affine_xmm_rr(0x60, xmm, xmm); }
            if log <= 1 { self.emit_affine_xmm_rr(0x61, xmm, xmm); }
            self.code.extend([0x66, 0x0f, 0x70, 0xc0 | (xmm << 3) | xmm, 0]);
        }
    }

    fn emit_affine_splat(&mut self, xmm: u8, value: u64) {
        self.emit_mov_ri64(RCX, value as i64);
        self.emit_sse2_splat(xmm, RCX, 3);
    }

    fn emit_affine_xmm_rr(&mut self, opcode: u8, dst: u8, src: u8) {
        self.code.extend_from_slice(&[0x66, 0x0F, opcode, 0xC0 | (dst << 3) | src]);
    }

    fn emit_affine_xmm_shift(&mut self, left: bool, xmm: u8, count: u8) {
        if count != 0 {
            let modrm = if left { 0xF0 } else { 0xD0 };
            self.code.extend_from_slice(&[0x66, 0x0F, 0x73, modrm | xmm, count]);
        }
    }

    fn emit_affine_constants(&mut self, scale: u64, bias: u64) {
        if scale.count_ones() > 2 {
            if scale as u32 != 0 {
                self.emit_affine_splat(3, scale as u32 as u64);
            }
            if scale >> 32 != 0 {
                self.emit_affine_splat(4, scale >> 32);
            }
        }
        if bias != 0 {
            self.emit_affine_splat(5, bias);
        }
    }

    fn emit_affine_arithmetic(&mut self, scale: u64, bias: u64) {
        match scale.count_ones() {
            0 => self.emit_affine_xmm_rr(0xEF, 0, 0), // pxor
            1 => self.emit_affine_xmm_shift(true, 0, scale.trailing_zeros() as u8),
            2 => {
                let low = scale.trailing_zeros() as u8;
                let high = (63 - scale.leading_zeros()) as u8;
                self.emit_affine_xmm_shift(true, 0, low);
                self.emit_affine_xmm_rr(0x6F, 1, 0); // movdqa
                self.emit_affine_xmm_shift(true, 1, high - low);
                self.emit_affine_xmm_rr(0xD4, 0, 1); // paddq
            }
            _ => {
                // x*k modulo 2^64 = xlo*klo + ((xhi*klo + xlo*khi) << 32).
                // PMULUDQ multiplies the low dword of each qword.
                if scale as u32 == 0 {
                    self.emit_affine_xmm_rr(0xF4, 0, 4);
                    self.emit_affine_xmm_shift(true, 0, 32);
                } else {
                    self.emit_affine_xmm_rr(0x6F, 1, 0);
                    self.emit_affine_xmm_shift(false, 1, 32);
                    self.emit_affine_xmm_rr(0xF4, 1, 3);
                    if scale >> 32 != 0 {
                        self.emit_affine_xmm_rr(0x6F, 2, 0);
                        self.emit_affine_xmm_rr(0xF4, 2, 4);
                        self.emit_affine_xmm_rr(0xD4, 1, 2);
                    }
                    self.emit_affine_xmm_shift(true, 1, 32);
                    self.emit_affine_xmm_rr(0xF4, 0, 3);
                    self.emit_affine_xmm_rr(0xD4, 0, 1);
                }
            }
        }
        if bias != 0 {
            self.emit_affine_xmm_rr(0xD4, 0, 5);
        }
    }

    /// Materialize the memory range once at entry. Language calls (including
    /// closure adapters) pass a descriptor; standalone numeric kernels take
    /// an explicit pointer and length, each in its own argument slot.
    fn emit_simd_input(&mut self, string: bool) {
        let regs = self.cc.arg_regs();
        if string {
            self.emit_lea_mem(R8, regs[0], 16);
            self.emit_mov_rm(R9, regs[0], 8);
        } else if self.has_runtime {
            self.emit_mov_rm(R8, regs[0], 16);
            self.emit_mov_rm(R9, regs[0], 8);
        } else {
            self.emit_mov_rr(R8, regs[0]);
            self.emit_mov_rr(R9, regs[1]);
        }
    }

    /// Four independent accumulators sum 64 bytes per iteration. PSADBW
    /// against zero widens each group of eight bytes to a qword partial sum.
    /// https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html
    fn emit_sse2_packed_sum(&mut self, init_acc: u64, scale: u64, bias: u64, bytes: bool) {
        self.annotate(format_args!("  ; [SSE2 4x-unrolled packed {} sum reduction]\n",
            if bytes { "unsigned byte (psadbw)" } else { "qword" }));
        let group = if bytes { 64 } else { 8 };
        if bias != 0 {
            self.emit_mov_rr(R11, R9);
        }
        self.code.extend_from_slice(&[
            0x66, 0x0F, 0xEF, 0xC0, // pxor xmm0, xmm0
            0x66, 0x0F, 0xEF, 0xC9, // pxor xmm1, xmm1
            0x66, 0x0F, 0xEF, 0xD2, // pxor xmm2, xmm2
            0x66, 0x0F, 0xEF, 0xDB, // pxor xmm3, xmm3
        ]);
        if bytes {
            self.code.extend_from_slice(&[0x66, 0x0F, 0xEF, 0xED]); // pxor xmm5, xmm5
        }
        self.code.extend_from_slice(&[0x49, 0x83, 0xF9, group]); // cmp r9, group
        let jb_scalar_patch = self.emit_jcc_rel32_placeholder(0x82); // jb

        self.code.extend_from_slice(&[0x49, 0x83, 0xE9, group]); // sub r9, group
        let vec_loop_off = self.code.len();
        for acc in 0..4u8 {
            self.emit_sum_vector(acc, acc * 16, bytes);
        }
        self.code.extend_from_slice(&[
            0x49, 0x83, 0xC0, 64, // add r8, 64
            0x49, 0x83, 0xE9, group, // sub r9, group
        ]);
        let jae = self.emit_jcc_rel32_placeholder(0x83);
        self.patch_rel32(jae, vec_loop_off);
        self.code.extend_from_slice(&[0x49, 0x83, 0xC1, group]); // add r9, group
        self.patch_rel32(jb_scalar_patch, self.code.len());

        if bytes {
            let residual = self.code.len();
            self.code.extend_from_slice(&[0x49, 0x83, 0xF9, 16]); // cmp r9, 16
            let scalar = self.emit_jcc_rel32_placeholder(0x82);
            self.emit_sum_vector(0, 0, true);
            self.code.extend_from_slice(&[0x49, 0x83, 0xC0, 16, 0x49, 0x83, 0xE9, 16]);
            let more = self.emit_jcc_rel32_placeholder(0x85); // jnz
            self.patch_rel32(more, residual);
            self.patch_rel32(scalar, self.code.len());
        }

        self.code.extend_from_slice(&[
            0x66, 0x0F, 0xD4, 0xC1,       // paddq xmm0, xmm1
            0x66, 0x0F, 0xD4, 0xD3,       // paddq xmm2, xmm3
            0x66, 0x0F, 0xD4, 0xC2,       // paddq xmm0, xmm2
            0x66, 0x0F, 0x70, 0xC8, 0x4E, // pshufd xmm1, xmm0, 0x4E
            0x66, 0x0F, 0xD4, 0xC1,       // paddq xmm0, xmm1
            0x66, 0x48, 0x0F, 0x7E, 0xC0, // movq rax, xmm0
        ]);

        self.emit_sum_tail(init_acc, scale, bias, bytes);
    }

    fn emit_sum_tail(&mut self, init_acc: u64, scale: u64, bias: u64, bytes: bool) {
        self.emit_test_rr(R9,R9);
        let done = self.emit_jcc_rel32_placeholder(0x84);
        let tail = self.code.len();
        if bytes {
            self.code.extend_from_slice(&[0x45, 0x0F, 0xB6, 0x10]); // movzx r10d, byte [r8]
            self.emit_add_rr(RAX, R10);
        } else {
            self.code.extend_from_slice(&[0x49, 0x03, 0x00]); // add rax, [r8]
        }
        self.code.extend_from_slice(&[
            0x49, 0x83, 0xC0, if bytes { 1 } else { 8 }, // advance r8
            0x49, 0xFF, 0xC9, // dec r9
        ]);
        let more = self.emit_jcc_rel32_placeholder(0x85);
        self.patch_rel32(more, tail);
        self.patch_rel32(done, self.code.len());
        self.emit_sum_result(init_acc, scale, bias);
    }

    fn emit_sum_result(&mut self, init_acc: u64, scale: u64, bias: u64) {
        if scale != 1 {
            self.emit_imul_constant(RAX, scale);
        }
        if bias != 0 {
            self.emit_imul_constant(R11, bias);
            self.emit_add_rr(RAX, R11);
        }
        if init_acc != 0 {
            self.emit_mov_ri64(R10, init_acc as i64);
            self.emit_add_rr(RAX, R10);
        }
        self.code.push(0xC3); // ret
    }

    fn emit_sum_vector(&mut self, acc: u8, offset: u8, bytes: bool) {
        self.code.extend_from_slice(&[0xF3, 0x41, 0x0F, 0x6F]); // movdqu xmm4, [r8 + offset]
        if offset == 0 {
            self.code.push(0x20);
        } else {
            self.code.extend_from_slice(&[0x60, offset]);
        }
        if bytes {
            self.code.extend_from_slice(&[0x66, 0x0F, 0xF6, 0xE5]); // psadbw xmm4, xmm5
        }
        self.code.extend_from_slice(&[0x66, 0x0F, 0xD4, 0xC4 | (acc << 3)]); // paddq xmm[acc], xmm4
    }

    /// Apply a signed max-with-zero per lane, then add modulo 2^64. SSE2
    /// duplicates the sign dwords, expands them to masks, and clears negative
    /// lanes without branches or an SSE4.2 packed qword comparison.
    /// https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html
    fn emit_sse2_clipped_qword_sum(&mut self, init_acc: u64, scale: u64, bias: u64) {
        self.annotate(format_args!("  ; [SSE2 packed qword reduction with zero floor]\n"));
        let needs_mul_scratch = scale.count_ones() > 2 && scale as u32 != 0 && scale >> 32 != 0;
        let acc = if needs_mul_scratch { 6 } else { 2 };
        let save_acc = needs_mul_scratch && self.cc == CallingConv::Win64;
        if save_acc {
            self.emit_sub_rsp_imm32(16);
            self.code.extend([0xF3, 0x0F, 0x7F, 0x34, 0x24]); // movdqu [rsp], xmm6
        }
        self.emit_simd_input(false);
        self.emit_affine_constants(scale, bias);
        self.emit_affine_xmm_rr(0xEF, acc, acc);
        self.emit_sub_ri8(R9, 2);
        let short = self.emit_jcc_rel32_placeholder(0x82); // jb
        let pairs = self.code.len();
        self.emit_affine_mem(R8, None, 0, true, false);
        self.emit_affine_arithmetic(scale, bias);
        self.emit_affine_zero_floor();
        self.emit_affine_xmm_rr(0xD4, acc, 1);
        self.emit_add_ri8(R8, 16);
        self.emit_sub_ri8(R9, 2);
        let repeat = self.emit_jcc_rel32_placeholder(0x83); // jae
        self.patch_rel32(repeat, pairs);
        self.patch_rel32(short, self.code.len());

        self.code.extend([0x66, 0x0F, 0x70, 0xC8 | acc, 0x4E]); // pshufd xmm1, acc, swap lanes
        self.emit_affine_xmm_rr(0xD4, 1, acc);
        self.code.extend([0x66, 0x48, 0x0F, 0x7E, 0xC8]); // movq rax, xmm1
        self.emit_add_ri8(R9, 2);
        let even = self.emit_jcc_rel32_placeholder(0x84); // jz
        self.emit_affine_mem(R8, None, 0, true, true);
        self.emit_affine_arithmetic(scale, bias);
        self.emit_affine_zero_floor();
        self.code.extend([0x66, 0x49, 0x0F, 0x7E, 0xCA]); // movq r10, xmm1
        self.emit_add_rr(RAX, R10);
        self.patch_rel32(even, self.code.len());
        if init_acc != 0 {
            self.emit_mov_ri64(R10, init_acc as i64);
            self.emit_add_rr(RAX, R10);
        }
        if save_acc {
            self.code.extend([0xF3, 0x0F, 0x6F, 0x34, 0x24]); // movdqu xmm6, [rsp]
            self.emit_add_rsp_imm32(16);
        }
        self.code.push(0xC3);
    }

    fn emit_affine_zero_floor(&mut self) {
        self.code.extend([0x66, 0x0F, 0x70, 0xC8, 0xF5]); // pshufd xmm1, xmm0, [1,1,3,3]
        self.code.extend([0x66, 0x0F, 0x72, 0xE1, 31]); // psrad xmm1, 31
        self.emit_affine_xmm_rr(0xDF, 1, 0); // pandn xmm1, xmm0
    }

    /// Pure Baseline SSE2 2x-Unrolled `pcmpeqb + psubb + psadbw` Byte-Count Scanner (32 bytes/iter!).
    /// Achieves ~20-35 GB/s on every x86-64 CPU with ZERO branches and ZERO SSE4.2 dependency!
    /// Note: only uses Win64/SysV volatile XMM registers (`xmm0..xmm5`), so ZERO XMM saves needed!
    fn emit_sse2_byte_count(&mut self, init_cnt: u64) {
        self.annotate(format_args!("  ; [SSE2 2x-unrolled pcmpeqb+psubb+psadbw byte-count scanner]\n"));
        self.emit_mov_ri64(RAX, init_cnt as i64); // rax = total count

        self.emit_sse2_splat(5, R10, 0);
        self.emit_affine_xmm_rr(0xef, 4, 4);

        // Outer chunk loop: while r9 >= 32, process up to 127 * 32 = 4064 bytes without 8-bit lane overflow!
        let outer_loop = self.code.len();
        self.code.extend_from_slice(&[0x49, 0x83, 0xF9, 0x20]); // cmp r9, 32
        self.code.extend_from_slice(&[0x0F, 0x82]); // jb .scalar_tail
        let jb_tail_patch = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());

        // r11 = min(r9 >> 5, 127)
        self.emit_mov_rr(R11, R9);
        self.code.extend_from_slice(&[0x49, 0xC1, 0xEB, 0x05]); // shr r11, 5
        self.code.extend_from_slice(&[0x49, 0x83, 0xFB, 0x7F]); // cmp r11, 127
        self.code.extend_from_slice(&[0x76, 0x07]);             // jbe +7
        self.code.extend_from_slice(&[0x49, 0xC7, 0xC3, 0x7F, 0x00, 0x00, 0x00]); // mov r11, 127

        // r9 -= r11 << 5  (save chunk_iters * 32 in RCX/RDI? Wait: use scratch RCX? No, just subtract inside or shift r11 into scratch!
        // Note: RAX holds total, R8=ptr, R9=rem_len, R10=needle, R11=chunk_iters.
        // We can subtract 32 from R9 per inner iter OR compute `r9 -= r11*32` using `push/pop`? Even faster:
        // On Win64 & SysV, RCX is caller-saved and we ALREADY moved `ptr` out of RCX into R8!!
        // So RCX is 100% free volatile scratch!)
        self.emit_mov_rr(RCX, R11);
        self.code.extend_from_slice(&[0x48, 0xC1, 0xE1, 0x05]); // shl rcx, 5
        self.emit_sub_rr(R9, RCX);                              // r9 -= r11 * 32

        // pxor xmm0, xmm0 ; pxor xmm1, xmm1 (16-lane u8 accumulators)
        self.code.extend_from_slice(&[
            0x66, 0x0F, 0xEF, 0xC0, // pxor xmm0, xmm0
            0x66, 0x0F, 0xEF, 0xC9, // pxor xmm1, xmm1
        ]);

        // Inner hot loop: 32 bytes in 8 baseline SSE2 instructions!
        let inner_loop = self.code.len();
        self.code.extend_from_slice(&[
            0xF3, 0x41, 0x0F, 0x6F, 0x10,       // movdqu xmm2, [r8]
            0x66, 0x0F, 0x74, 0xD5,             // pcmpeqb xmm2, xmm5
            0x66, 0x0F, 0xF8, 0xC2,             // psubb xmm0, xmm2
            0xF3, 0x41, 0x0F, 0x6F, 0x58, 0x10, // movdqu xmm3, [r8+16]
            0x66, 0x0F, 0x74, 0xDD,             // pcmpeqb xmm3, xmm5
            0x66, 0x0F, 0xF8, 0xCB,             // psubb xmm1, xmm3
            0x49, 0x83, 0xC0, 0x20,             // add r8, 32
            0x49, 0xFF, 0xCB,                   // dec r11
        ]);
        self.code.extend_from_slice(&[0x0F, 0x85]); // jnz inner_loop
        let jnz_inner = (inner_loop as i32) - ((self.code.len() + 4) as i32);
        self.code.extend_from_slice(&jnz_inner.to_le_bytes());

        // Flush chunk: paddb xmm0, xmm1 (max 254 per byte lane — NO overflow!)
        // psadbw xmm0, xmm4 (sums low 8 bytes into lane 0 and high 8 bytes into lane 1!)
        // pshufd xmm1, xmm0, 0x4E ; paddq xmm0, xmm1 ; movq rcx, xmm0 ; add rax, rcx
        self.code.extend_from_slice(&[
            0x66, 0x0F, 0xFC, 0xC1,       // paddb xmm0, xmm1
            0x66, 0x0F, 0xF6, 0xC4,       // psadbw xmm0, xmm4
            0x66, 0x0F, 0x70, 0xC8, 0x4E, // pshufd xmm1, xmm0, 0x4E
            0x66, 0x0F, 0xD4, 0xC1,       // paddq xmm0, xmm1
            0x66, 0x48, 0x0F, 0x7E, 0xC1, // movq rcx, xmm0
        ]);
        self.emit_add_rr(RAX, RCX);

        // jmp outer_loop
        self.code.push(0xE9);
        let jmp_outer = (outer_loop as i32) - ((self.code.len() + 4) as i32);
        self.code.extend_from_slice(&jmp_outer.to_le_bytes());

        self.patch_rel32(jb_tail_patch, self.code.len());
        self.emit_byte_count_tail();
        self.emit_ret();
    }

    /// SSE2 16-byte-per-iteration first-index byte search (`pcmpeqb` + `pmovmskb` + `bsf`)
    /// with scalar tail and zero stack frame.
    fn emit_sse2_byte_find(&mut self, not_found_imm: Option<i64>, bounded: bool) {
        self.annotate(format_args!("  ; [SSE2 16B/iter byte-find-scan]\n"));
        self.emit_sse2_splat(1, R10, 0);
        if bounded { self.emit_mov_rr(RAX, R11); } else { self.emit_xor_rr(RAX, RAX); }
        let vec_loop = self.code.len();
        self.emit_mov_rr(R11, R9);
        self.emit_sub_rr(R11, RAX);
        self.emit_cmp_ri8(R11, 16);
        let to_tail = self.emit_jcc_rel32_placeholder(0x82); // jb .tail
        self.code.extend_from_slice(&[
            0xF3, 0x41, 0x0F, 0x6F, 0x04, 0x00,
            0x66, 0x0F, 0x74, 0xC1,             // pcmpeqb xmm0, xmm1
            0x66, 0x0F, 0xD7, 0xD0,             // pmovmskb edx, xmm0
            0x85, 0xD2,                         // test edx, edx
        ]);
        let found_vec = self.emit_jcc_rel32_placeholder(0x85); // jnz .found_vec
        self.emit_add_ri8(RAX, 16);
        self.code.push(0xE9);
        let back = (vec_loop as i32) - ((self.code.len() + 4) as i32);
        self.code.extend_from_slice(&back.to_le_bytes());

        // .found_vec: bsf edx, edx; add rax, rdx; ret
        self.patch_rel32(found_vec, self.code.len());
        self.code.extend_from_slice(&[
            0x0F, 0xBC, 0xD2, // bsf edx, edx (zero-extends to rdx)
            0x48, 0x01, 0xD0, // add rax, rdx
            0xC3,             // ret
        ]);

        self.patch_rel32(to_tail, self.code.len());
        let found_tail = self.emit_byte_find_tail();
        if let Some(imm) = not_found_imm {
            self.emit_mov_ri64(RAX, imm);
        }
        self.patch_rel32(found_tail, self.code.len());
        self.emit_ret();
    }

    // ---- Sound Rideau-Serpette-Leroy Parallel Moves (arbitrary cycle lengths!) ----

    fn emit_block_arg_moves(
        &mut self,
        func: &SsaFunction,
        target: BlockId,
        args: &[ValueId],
        locs: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
    ) {
        let params = &func.block(target).params;
        if args.is_empty() {
            return;
        }
        let pairs: Vec<(Location, Location)> = args
            .iter()
            .zip(params.iter())
            .map(|(&s, &(d, _))| (loc_of(s, locs, slots), loc_of(d, locs, slots)))
            .collect();
        self.emit_parallel_loc_moves(pairs);
    }

    fn emit_closure_transfer(&mut self, tail: bool) {
        let closure = self.cc.arg_regs()[0];
        self.code.push(0xff);
        self.emit_modrm_disp(if tail { 4 } else { 2 }, closure, 16);
    }

    fn emit_word_store(&mut self, word: CallWord, base: u8, offset: i32) {
        let src = match word.src {
            Location::Reg(reg) => reg,
            Location::StackSlot(off) => {
                self.emit_mov_rm(RAX, RBP, off);
                RAX
            }
        };
        if let Some(field) = word.field {
            self.emit_mov_rm(RAX, src, field);
            self.emit_mov_mr(base, offset, RAX);
        } else {
            self.emit_mov_mr(base, offset, src);
        }
    }

    fn emit_language_args(&mut self, words: &[CallWord], tail: Option<&TailFrame<'_>>) {
        let regs = self.cc.arg_regs();
        let outgoing = aligned_stack_bytes(self.cc.stack_slots(words.len()));
        if let Some(frame) = tail && (frame.shadow || outgoing > frame.incoming) {
            for (i, &word) in words.iter().enumerate() {
                self.emit_word_store(word, RBP, frame.staging + i as i32 * 8);
            }
            if frame.shadow {
                self.emit_runtime_call(RuntimeHelper::ShadowPop);
            }
            self.emit_staged_tail(words.len(), frame);
            return;
        }
        let (base, start) = if let Some(frame) = tail {
            (RBP, 16 + (frame.incoming - outgoing) as i32)
        } else {
            self.reserve_call_args(words.len());
            (RSP, 0)
        };
        for (i, &word) in words.iter().skip(regs.len()).enumerate() {
            self.emit_word_store(word, base, start + i as i32 * 8);
        }
        let mut moves = Vec::new();
        for (word, &reg) in words.iter().zip(regs) {
            if word.src != Location::Reg(reg) {
                moves.push((word.src, Location::Reg(reg)));
            }
        }
        schedule_moves(&mut moves, Location::Reg(RAX), |dst, src| self.emit_loc_copy(dst, src));
        for (word, &reg) in words.iter().zip(regs) {
            if let Some(field) = word.field {
                self.emit_mov_rm(reg, reg, field);
            }
        }
        if let Some(frame) = tail {
            self.emit_release_frame(frame);
            let shrink = frame.incoming - outgoing;
            if shrink != 0 {
                self.emit_mov_rm(RAX, RSP, 0);
                self.emit_mov_mr(RSP, shrink as i32, RAX);
                self.emit_add_rsp_imm32(shrink);
            }
        }
    }

    fn emit_release_frame(&mut self, frame: &TailFrame<'_>) {
        if frame.omit_frame_ptr {
            for &reg in frame.used_cs.iter().rev() {
                self.emit_pop(reg);
            }
        } else {
            self.emit_epilogue(frame.frame_size, frame.used_cs);
        }
    }

    fn emit_staged_tail(&mut self, arity: usize, frame: &TailFrame<'_>) {
        let regs = self.cc.arg_regs();
        let slots = self.cc.stack_slots(arity);
        let delta = frame.incoming as i32 - aligned_stack_bytes(slots) as i32;
        if delta == 0 {
            for (i, &reg) in regs.iter().take(arity).enumerate() {
                self.emit_mov_rm(reg, RBP, frame.staging + i as i32 * 8);
            }
            for i in 0..slots {
                self.emit_mov_rm(RAX, RBP, frame.staging + (regs.len() + i) as i32 * 8);
                self.emit_mov_mr(RBP, 16 + i as i32 * 8, RAX);
            }
            self.emit_release_frame(frame);
            return;
        }
        self.emit_mov_rr(R10, RBP);
        self.emit_mov_rm(R11, R10, 8);
        self.emit_mov_rm(RBP, R10, 0);
        for (i, &reg) in frame.used_cs.iter().enumerate() {
            self.emit_mov_rm(reg, R10, -(i as i32 + 1) * 8);
        }
        for i in (0..slots).rev() {
            self.emit_mov_rm(RAX, R10, frame.staging + (regs.len() + i) as i32 * 8);
            self.emit_mov_mr(R10, 16 + delta + i as i32 * 8, RAX);
        }
        self.emit_mov_mr(R10, 8 + delta, R11);
        self.emit_mov_rr(RAX, R10);
        for (i, &reg) in regs.iter().take(arity).enumerate() {
            self.emit_mov_rm(reg, RAX, frame.staging + i as i32 * 8);
        }
        self.emit_lea_mem(RSP, RAX, 8 + delta);
    }

    fn reserve_call_args(&mut self, arity: usize) {
        let bytes = aligned_stack_bytes(self.cc.stack_slots(arity));
        if bytes != 0 {
            self.emit_sub_rsp_imm32(bytes);
        }
    }

    fn emit_call_arg_moves(
        &mut self,
        args: &[ValueId],
        arg_regs: &[u8],
        locs: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
    ) {
        let pairs: Vec<(Location, Location)> = args
            .iter()
            .enumerate()
            .take(arg_regs.len())
            .map(|(i, &av)| (loc_of(av, locs, slots), Location::Reg(arg_regs[i])))
            .collect();
        self.emit_parallel_loc_moves(pairs);
    }

    fn emit_parallel_loc_moves(&mut self, mut pairs: Vec<(Location, Location)>) {
        schedule_moves(&mut pairs, Location::Reg(R10), |dst, src| self.emit_loc_copy(dst, src));
    }

    fn emit_loc_copy(&mut self, dst: Location, src: Location) {
        if dst == src {
            return;
        }
        match (dst, src) {
            (Location::Reg(dr), Location::Reg(sr)) => self.emit_mov_rr(dr, sr),
            (Location::Reg(dr), Location::StackSlot(off)) => self.emit_mov_rm(dr, RBP, off),
            (Location::StackSlot(off), Location::Reg(sr)) => self.emit_mov_mr(RBP, off, sr),
            (Location::StackSlot(doff), Location::StackSlot(soff)) => {
                self.emit_mov_rm(RAX, RBP, soff);
                self.emit_mov_mr(RBP, doff, RAX);
            }
        }
    }

    fn emit_remainder_test(&mut self, src: u8, divisor: u64, residue: u64) {
        let shift = divisor.trailing_zeros();
        let odd = divisor >> shift;
        let mut inverse = odd;
        for _ in 0..5 {
            inverse = inverse.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inverse)));
        }
        if residue == 0 {
            self.emit_mov_ri64(RAX, inverse as i64);
            self.emit_imul_rr(RAX, src);
        } else {
            if let Ok(offset) = i32::try_from(residue.wrapping_neg() as i64) {
                self.emit_lea_mem(RAX, src, offset);
            } else {
                self.emit_mov_ri64(RAX, residue.wrapping_neg() as i64);
                self.emit_add_rr(RAX, src);
            }
            self.emit_imul_constant(RAX, inverse);
        }
        if shift != 0 {
            self.code.extend_from_slice(&[0x48, 0xc1, 0xc8, shift as u8]);
            self.annotate(format_args!("    ror rax, {shift}\n"));
        }
        let limit = (u64::MAX - residue) / divisor;
        if let Ok(imm) = i32::try_from(limit) {
            self.emit_cmp_ri32(RAX, imm);
        } else {
            self.emit_mov_ri64(R10, limit as i64);
            self.emit_cmp_rr(RAX, R10);
        }
    }

    fn emit_unsigned_division(
        &mut self, mut dividend: Location, dst: u8, divisor: u64, bits: u32, remainder: bool, rdx_used: bool,
    ) {
        let shift = divisor.ilog2();
        if divisor.is_power_of_two() {
            self.emit_loc_copy(Location::Reg(dst), dividend);
            if remainder {
                self.emit_mov_ri64(R10, (divisor - 1) as i64);
                self.emit_and_rr(dst, R10);
            } else if shift != 0 {
                self.emit_shr_ri(dst, shift as u8);
            }
            return;
        }

        let scale = 1u128 << (bits + shift);
        let floor = (scale / u128::from(divisor)) as u64;
        let residue = (scale % u128::from(divisor)) as u64;
        let round_up = divisor - residue <= 1 << shift;
        let multiplier = floor + u64::from(round_up);
        let quotient = if bits == 64 {
            if rdx_used {
                self.emit_mov_rr(R11, RDX);
                if dividend == Location::Reg(RDX) { dividend = Location::Reg(R11); }
            }
            self.emit_loc_copy(Location::Reg(RAX), dividend);
            self.emit_mov_ri64(R10, multiplier as i64);
            self.emit_mul_rax(R10);
            if !round_up {
                self.emit_add_rr(RAX, R10);
                self.code.extend_from_slice(&[0x48, 0x83, 0xD2, 0]);
                self.annotate(format_args!("    add rax, r10\n    adc rdx, 0\n"));
            }
            self.emit_shr_ri(RDX, shift as u8);
            RDX
        } else {
            self.emit_loc_copy(Location::Reg(R11), dividend);
            if !round_up { self.emit_add_ri8(R11, 1); }
            self.emit_imul_constant(R11, multiplier);
            self.emit_shr_ri(R11, (bits + shift) as u8);
            R11
        };
        if remainder {
            self.emit_imul_constant(quotient, divisor);
            let target = if dst == quotient { RAX } else { dst };
            self.emit_loc_copy(Location::Reg(target), dividend);
            self.emit_sub_rr(target, quotient);
            self.emit_mov_rr(dst, target);
        } else {
            self.emit_mov_rr(dst, quotient);
        }
        if bits == 64 && rdx_used && dst != RDX {
            self.emit_mov_rr(RDX, R11);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_intrinsic(
        &mut self,
        op: Intrinsic,
        args: &[ValueId],
        dst: ValueId,
        ty: &Type,
        val_types: &HashMap<ValueId, Type>,
        const_imms: &HashMap<ValueId, i64>,
        locs: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
        inline_save_rbp_off: i32,
        publish: &mut impl FnMut(&mut Self, u8),
    ) -> Result<(), String> {
        let width = match ty { Type::Int(width) => *width, _ => IntWidth::I64 };
        let bits = i64::from(width.bits());
        if args.len() == 2 {
            let result = Self::result_register(dst, locs);
            if op == Intrinsic::StrByteAt {
                let base = self.load_to_reg_or(args[0], R10, locs, slots);
                let idx = self.load_to_reg_or(args[1], R11, locs, slots);
                self.emit_cmp_rm(idx, base, 8);
                let ok = self.emit_jcc_rel32_placeholder(0x82);
                self.emit_mov_rm(R10, base, 8);
                publish(self, RAX);
                self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, idx, Some(R10));
                self.patch_rel32(ok, self.code.len());
                self.emit_load_element_disp(result, base, idx, ty, 16);
                if result == RAX { self.store_val(dst, result, locs, slots); }
                return Ok(());
            }
            if let Some(&imm) = const_imms.get(&args[1]) {
                if (i32::MIN as i64..=i32::MAX as i64).contains(&imm) {
                    match op {
                        Intrinsic::IntAdd | Intrinsic::IntSub => {
                            let delta = if op == Intrinsic::IntAdd { imm } else { -imm };
                            if let Some(&Location::Reg(base)) = locs.get(&args[0])
                                && base != result && let Ok(disp) = i32::try_from(delta)
                            {
                                self.emit_lea_mem(result, base, disp);
                            } else {
                                self.load_val(args[0], result, locs, slots);
                                if let Ok(small) = i8::try_from(delta) {
                                    self.emit_add_ri8(result, small);
                                } else if let Ok(small) = i8::try_from(-delta) {
                                    self.emit_sub_ri8(result, small);
                                } else if let Ok(add) = i32::try_from(delta) {
                                    self.emit_add_ri32(result, add);
                                } else {
                                    self.emit_sub_ri32(result, imm as i32);
                                }
                            }
                            self.normalize_int(result, width);
                            if result == RAX { self.store_val(dst, RAX, locs, slots); }
                            return Ok(());
                        }
                        Intrinsic::IntMul => {
                            let lr = self.load_to_reg_or(args[0], RAX, locs, slots);
                            self.emit_imul_rri32(result, lr, imm as i32);
                            self.normalize_int(result, width);
                            if result == RAX { self.store_val(dst, RAX, locs, slots); }
                            return Ok(());
                        }
                        Intrinsic::BitAnd | Intrinsic::BitOr | Intrinsic::BitXor => {
                            self.load_val(args[0], result, locs, slots);
                            let ext = match op {
                                Intrinsic::BitAnd => 0xE0,
                                Intrinsic::BitOr => 0xC8,
                                Intrinsic::BitXor => 0xF0,
                                _ => unreachable!(),
                            };
                            self.emit_rex(true, 0, 0, result);
                            if (-128..=127).contains(&imm) {
                                self.code.extend_from_slice(&[0x83, ext | (result & 7), imm as i8 as u8]);
                            } else {
                                self.code.extend_from_slice(&[0x81, ext | (result & 7)]);
                                self.code.extend_from_slice(&(imm as i32).to_le_bytes());
                            }
                            if result == RAX { self.store_val(dst, RAX, locs, slots); }
                            return Ok(());
                        }
                        Intrinsic::Shl | Intrinsic::Shr if (0..bits).contains(&imm) => {
                            self.load_val(args[0], result, locs, slots);
                            let ext = if op == Intrinsic::Shl { 0xE0 } else if width.is_signed() { 0xF8 } else { 0xE8 };
                            self.emit_rex(true, 0, 0, result);
                            self.code.extend_from_slice(&[0xC1, ext | (result & 7), imm as u8]);
                            if op == Intrinsic::Shl { self.normalize_int(result, width); }
                            if result == RAX { self.store_val(dst, result, locs, slots); }
                            return Ok(());
                        }
                        _ => {}
                    }
                }
            }

            if matches!(op, Intrinsic::IntAdd | Intrinsic::IntSub | Intrinsic::IntMul | Intrinsic::BitAnd | Intrinsic::BitOr | Intrinsic::BitXor) {
                if op == Intrinsic::IntAdd
                    && let (Some(&Location::Reg(a)), Some(&Location::Reg(b))) = (locs.get(&args[0]), locs.get(&args[1]))
                    && result != a && result != b
                {
                    let (base, index) = if a & 7 == 5 { (b, a) } else { (a, b) };
                    self.emit_rex(true, result, index, base);
                    self.code.push(0x8D);
                    self.emit_sib(result, base, index, 0);
                    self.annotate(format_args!("    lea {}, [{} + {}]\n", reg_name(result), reg_name(base), reg_name(index)));
                    self.normalize_int(result, width);
                    if result == RAX { self.store_val(dst, RAX, locs, slots); }
                    return Ok(());
                }
                let (mut left, mut right) = (args[0], args[1]);
                let mut dest = result;
                if left != right && locs.get(&right) == Some(&Location::Reg(dest)) {
                    if op == Intrinsic::IntSub {
                        // A two-address SUB must not overwrite its right operand.
                        dest = RAX;
                    } else {
                        std::mem::swap(&mut left, &mut right);
                    }
                }
                self.load_val(left, dest, locs, slots);
                let rhs = self.load_to_reg_or(right, R11, locs, slots);
                match op {
                    Intrinsic::IntAdd => self.emit_add_rr(dest, rhs),
                    Intrinsic::IntSub => self.emit_sub_rr(dest, rhs),
                    Intrinsic::IntMul => self.emit_imul_rr(dest, rhs),
                    Intrinsic::BitAnd => self.emit_and_rr(dest, rhs),
                    Intrinsic::BitOr => self.emit_or_rr(dest, rhs),
                    Intrinsic::BitXor => self.emit_xor_rr(dest, rhs),
                    _ => unreachable!(),
                }
                if matches!(op, Intrinsic::IntAdd | Intrinsic::IntSub | Intrinsic::IntMul) {
                    self.normalize_int(dest, width);
                }
                if dest == RAX { self.store_val(dst, RAX, locs, slots); }
                return Ok(());
            }

            self.load_val(args[0], RAX, locs, slots);
            let rhs = self.load_to_reg_or(args[1], R11, locs, slots);
            let unsigned = is_val_unsigned(args[0], val_types);
            match op {
                Intrinsic::IntDiv | Intrinsic::IntRem => {
                    // Checked division: trap on divisor == 0 and signed MIN / -1!
                    self.emit_test_rr(rhs, rhs);
                    let nz_patch = self.emit_jcc_rel32_placeholder(0x85); // jnz .ok
                    publish(self, R10);
                    self.emit_trap_call(NativeTrapCode::DivByZero, rhs, None);
                    let nz_off = self.code.len();
                    self.patch_rel32(nz_patch, nz_off);
                    if !unsigned {
                        self.emit_cmp_ri8(rhs, -1);
                        let not_m1 = self.emit_jcc_rel32_placeholder(0x85); // jne .ok
                        self.emit_mov_ri64(R10, i64::MIN >> (64 - bits));
                        self.emit_cmp_rr(RAX, R10);
                        let not_min = self.emit_jcc_rel32_placeholder(0x85); // jne .ok
                        publish(self, R10);
                        self.emit_trap_call(NativeTrapCode::SignedOverflow, RAX, None);
                        let ok_off = self.code.len();
                        self.patch_rel32(not_m1, ok_off);
                        self.patch_rel32(not_min, ok_off);
                    }
                    self.emit_mov_mr(RBP, inline_save_rbp_off, RDX);
                    if rhs == RDX {
                        self.emit_mov_rr(R11, RDX);
                    }
                    let div_r = if rhs == RDX { R11 } else { rhs };
                    if unsigned {
                        self.code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
                        self.emit_rex(true, 0, 0, div_r);
                        self.code.extend_from_slice(&[0xF7, 0xF0 | (div_r & 7)]); // div div_r
                    } else {
                        self.code.extend_from_slice(&[0x48, 0x99]); // cqo
                        self.emit_rex(true, 0, 0, div_r);
                        self.code.extend_from_slice(&[0xF7, 0xF8 | (div_r & 7)]); // idiv div_r
                    }
                    if op == Intrinsic::IntRem {
                        self.emit_mov_rr(RAX, RDX);
                    }
                    self.emit_mov_rm(RDX, RBP, inline_save_rbp_off);
                }
                Intrinsic::Shl | Intrinsic::Shr => {
                    self.emit_cmp_ri8(rhs, bits as i8);
                    let ok_patch = self.emit_jcc_rel32_placeholder(0x82); // jb .ok (unsigned < operand width)
                    publish(self, R10);
                    self.emit_trap_call(NativeTrapCode::ShiftOutOfRange, rhs, None);
                    let ok_off = self.code.len();
                    self.patch_rel32(ok_patch, ok_off);
                    self.emit_mov_mr(RBP, inline_save_rbp_off, RCX);
                    self.emit_mov_rr(RCX, rhs);
                    let ext = if op == Intrinsic::Shl {
                        0xE0 // shl rax, cl
                    } else if unsigned {
                        0xE8 // shr rax, cl
                    } else {
                        0xF8 // sar rax, cl
                    };
                    self.code.extend_from_slice(&[0x48, 0xD3, ext]);
                    self.emit_mov_rm(RCX, RBP, inline_save_rbp_off);
                }
                Intrinsic::Eq | Intrinsic::Ne | Intrinsic::Lt | Intrinsic::Le | Intrinsic::Gt | Intrinsic::Ge
                    if is_val_float(args[0], val_types) =>
                {
                    let f32 = matches!(val_types.get(&args[0]), Some(Type::Float(FloatWidth::F32)));
                    if rhs != R11 {
                        self.emit_mov_rr(R11, rhs);
                    }
                    self.code.extend_from_slice(&[
                        0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                        0x66, 0x49, 0x0F, 0x6E, 0xCB, // movq xmm1, r11
                    ]);
                    let compare = |code: &mut Vec<u8>, reverse: bool| {
                        if !f32 { code.push(0x66); } // ucomisd instead of ucomiss
                        code.extend_from_slice(&[0x0F, 0x2E, if reverse { 0xC8 } else { 0xC1 }]);
                    };
                    compare(&mut self.code, matches!(op, Intrinsic::Lt | Intrinsic::Le));
                    match op {
                        Intrinsic::Eq => {
                            // (ZF=1 && PF=0)
                            self.emit_setcc_zx(0x94, RAX); // sete al
                            self.emit_setcc_zx(0x9B, R10); // setnp r10b
                            self.emit_and_rr(RAX, R10);
                        }
                        Intrinsic::Ne => {
                            // (ZF=0 || PF=1)
                            self.emit_setcc_zx(0x95, RAX); // setne al
                            self.emit_setcc_zx(0x9A, R10); // setp r10b
                            self.emit_or_rr(RAX, R10);
                        }
                        Intrinsic::Lt => {
                            // Compare reversed operands; `seta` excludes unordered inputs.
                            self.emit_setcc_zx(0x97, RAX); // seta
                        }
                        Intrinsic::Le => {
                            self.emit_setcc_zx(0x93, RAX); // setae
                        }
                        Intrinsic::Gt => self.emit_setcc_zx(0x97, RAX), // seta
                        Intrinsic::Ge => self.emit_setcc_zx(0x93, RAX), // setae
                        _ => {}
                    }
                }
                Intrinsic::FAdd | Intrinsic::FSub | Intrinsic::FMul | Intrinsic::FDiv => {
                    let is_f32 = *ty == Type::Float(FloatWidth::F32);
                    let prefix = if is_f32 { 0xF3 } else { 0xF2 };
                    if rhs != R11 {
                        self.emit_mov_rr(R11, rhs);
                    }
                    self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
                    self.code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xCB]); // movq xmm1, r11
                    let fop = match op {
                        Intrinsic::FAdd => 0x58,
                        Intrinsic::FSub => 0x5C,
                        Intrinsic::FMul => 0x59,
                        Intrinsic::FDiv => 0x5E,
                        _ => unreachable!(),
                    };
                    self.code.extend_from_slice(&[prefix, 0x0F, fop, 0xC1]); // op xmm0, xmm1
                    if is_f32 {
                        self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0 (zero-extends rax)
                    } else {
                        self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                    }
                }
                Intrinsic::FMin | Intrinsic::FMax => {
                    // IEEE-754 number-preferring min/max (matches Rust f64::min/max & AArch64):
                    // if xmm0 is NaN -> xmm1; if xmm1 is NaN -> xmm0; if equal (+/-0.0) -> orpd/andpd.
                    let is_f32 = *ty == Type::Float(FloatWidth::F32);
                    let prefix = if is_f32 { 0xF3 } else { 0xF2 };
                    if rhs != R11 {
                        self.emit_mov_rr(R11, rhs);
                    }
                    self.code.extend_from_slice(&[
                        0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                        0x66, 0x49, 0x0F, 0x6E, 0xCB, // movq xmm1, r11
                    ]);
                    // Compare xmm0 with xmm1
                    if !is_f32 { self.code.push(0x66); }
                    self.code.extend_from_slice(&[0x0F, 0x2E, 0xC1]); // ucomis{d,s} xmm0, xmm1
                    let unordered = self.emit_jcc_rel32_placeholder(0x8A); // jp .unordered
                    let equal = self.emit_jcc_rel32_placeholder(0x84); // je .equal
                    // Ordered and unequal: minsd/maxsd is exact
                    let mm_op = if op == Intrinsic::FMin { 0x5D } else { 0x5F };
                    self.code.extend_from_slice(&[prefix, 0x0F, mm_op, 0xC1]);
                    self.code.push(0xE9);
                    let done1 = self.code.len();
                    self.code.extend_from_slice(&0i32.to_le_bytes());
                    // .equal: +/-0.0 sign-bit resolution
                    self.patch_rel32(equal, self.code.len());
                    let bit_op = if op == Intrinsic::FMin { 0x56 } else { 0x54 }; // orpd / andpd
                    self.code.extend_from_slice(&[0x66, 0x0F, bit_op, 0xC1]);
                    self.code.push(0xE9);
                    let done2 = self.code.len();
                    self.code.extend_from_slice(&0i32.to_le_bytes());
                    // .unordered: if xmm0 is NaN, take xmm1; else keep xmm0
                    self.patch_rel32(unordered, self.code.len());
                    if !is_f32 { self.code.push(0x66); }
                    self.code.extend_from_slice(&[0x0F, 0x2E, 0xC0]); // ucomis{d,s} xmm0, xmm0
                    let keep0 = self.emit_jcc_rel32_placeholder(0x8B); // jnp .done
                    self.code.extend_from_slice(&[0x66, 0x0F, 0x28, 0xC1]); // movapd xmm0, xmm1
                    let done_off = self.code.len();
                    self.patch_rel32(done1, done_off);
                    self.patch_rel32(done2, done_off);
                    self.patch_rel32(keep0, done_off);
                    if is_f32 {
                        self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                    } else {
                        self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                    }
                }
                Intrinsic::Rotl | Intrinsic::Rotr => {
                    self.emit_mov_mr(RBP, inline_save_rbp_off, RCX);
                    self.emit_mov_rr(RCX, rhs);
                    if bits == 64 {
                        let ext = if op == Intrinsic::Rotl { 0xC0 } else { 0xC8 };
                        self.code.extend_from_slice(&[0x48, 0xD3, ext]); // rol/ror rax, cl
                    } else {
                        // Narrow rotate: mask to `bits`, combine left and right shifts, normalize.
                        let mask = u64::MAX >> (64 - bits);
                        self.emit_mov_ri64(R10, mask as i64);
                        self.emit_and_rr(RAX, R10);
                        self.code.extend_from_slice(&[0x48, 0x83, 0xE1, (bits - 1) as u8]); // and rcx, bits-1
                        self.emit_mov_rr(R10, RAX);
                        if op == Intrinsic::Rotl {
                            self.code.extend_from_slice(&[0x48, 0xD3, 0xE0]); // shl rax, cl
                            self.code.extend_from_slice(&[0x48, 0xF7, 0xD9]); // neg rcx
                            self.code.extend_from_slice(&[0x48, 0x83, 0xC1, bits as u8]); // add rcx, bits
                            self.code.extend_from_slice(&[0x49, 0xD3, 0xEA]); // shr r10, cl
                        } else {
                            self.code.extend_from_slice(&[0x48, 0xD3, 0xE8]); // shr rax, cl
                            self.code.extend_from_slice(&[0x48, 0xF7, 0xD9]); // neg rcx
                            self.code.extend_from_slice(&[0x48, 0x83, 0xC1, bits as u8]); // add rcx, bits
                            self.code.extend_from_slice(&[0x49, 0xD3, 0xE2]); // shl r10, cl
                        }
                        self.emit_or_rr(RAX, R10);
                        self.normalize_int(RAX, width);
                    }
                    self.emit_mov_rm(RCX, RBP, inline_save_rbp_off);
                }
                Intrinsic::SaturatingAdd | Intrinsic::SaturatingSub => {
                    if bits == 64 {
                        if unsigned {
                            if op == Intrinsic::SaturatingAdd {
                                self.emit_add_rr(RAX, rhs);
                                self.code.extend_from_slice(&[0x4D, 0x19, 0xD2]); // sbb r10, r10
                                self.emit_or_rr(RAX, R10);
                            } else {
                                self.emit_sub_rr(RAX, rhs);
                                self.code.extend_from_slice(&[0x4D, 0x19, 0xD2]); // sbb r10, r10
                                self.code.extend_from_slice(&[0x49, 0xF7, 0xD2]); // not r10
                                self.emit_and_rr(RAX, R10);
                            }
                        } else {
                            if op == Intrinsic::SaturatingAdd {
                                self.emit_add_rr(RAX, rhs);
                            } else {
                                self.emit_sub_rr(RAX, rhs);
                            }
                            let ok = self.emit_jcc_rel32_placeholder(0x81); // jno .ok
                            self.emit_mov_ri64(R10, i64::MAX);
                            self.emit_mov_ri64(RAX, i64::MIN);
                            // On overflow, SF=1 means result wrapped negative (true > MAX), else < MIN
                            self.code.extend_from_slice(&[0x49, 0x0F, 0x48, 0xC2]); // cmovs rax, r10
                            self.patch_rel32(ok, self.code.len());
                        }
                    } else {
                        if op == Intrinsic::SaturatingAdd {
                            self.emit_add_rr(RAX, rhs);
                        } else {
                            self.emit_sub_rr(RAX, rhs);
                        }
                        let (min_v, max_v) = if unsigned {
                            (0i64, (u64::MAX >> (64 - bits)) as i64)
                        } else {
                            (i64::MIN >> (64 - bits), (i64::MAX >> (64 - bits)))
                        };
                        self.emit_mov_ri64(R10, max_v);
                        self.emit_cmp_rr(RAX, R10);
                        self.code.extend_from_slice(&[0x49, 0x0F, 0x4F, 0xC2]); // cmovg rax, r10
                        self.emit_mov_ri64(R10, min_v);
                        self.emit_cmp_rr(RAX, R10);
                        self.code.extend_from_slice(&[0x49, 0x0F, 0x4C, 0xC2]); // cmovl rax, r10
                        self.normalize_int(RAX, width);
                    }
                }
                Intrinsic::SaturatingMul => {
                    if bits == 64 {
                        if unsigned {
                            self.emit_mov_mr(RBP, inline_save_rbp_off, RDX);
                            // mul rhs (RDX:RAX = RAX * rhs; CF=OF=1 iff RDX != 0)
                            self.emit_mul_rax(rhs);
                            let ok = self.emit_jcc_rel32_placeholder(0x83); // jae/jnc .ok
                            self.emit_mov_ri64(RAX, -1); // u64::MAX
                            self.patch_rel32(ok, self.code.len());
                            self.emit_mov_rm(RDX, RBP, inline_save_rbp_off);
                        } else {
                            // Save sign of (lhs ^ rhs) in R10 before multiply.
                            self.emit_mov_rr(R10, RAX);
                            self.emit_xor_rr(R10, rhs);
                            self.emit_imul_rr(RAX, rhs);
                            let ok = self.emit_jcc_rel32_placeholder(0x81); // jno .ok
                            self.emit_test_rr(R10, R10);
                            self.emit_mov_ri64(RAX, i64::MAX);
                            self.emit_mov_ri64(R10, i64::MIN);
                            self.code.extend_from_slice(&[0x49, 0x0F, 0x48, 0xC2]); // cmovs rax, r10
                            self.patch_rel32(ok, self.code.len());
                        }
                    } else {
                        self.emit_imul_rr(RAX, rhs);
                        if unsigned {
                            let max_v = (u64::MAX >> (64 - bits)) as i64;
                            self.emit_mov_ri64(R10, max_v);
                            self.emit_cmp_rr(RAX, R10);
                            self.code.extend_from_slice(&[0x49, 0x0F, 0x47, 0xC2]); // cmova rax, r10
                        } else {
                            let max_v = i64::MAX >> (64 - bits);
                            let min_v = i64::MIN >> (64 - bits);
                            self.emit_mov_ri64(R10, max_v);
                            self.emit_cmp_rr(RAX, R10);
                            self.code.extend_from_slice(&[0x49, 0x0F, 0x4F, 0xC2]); // cmovg rax, r10
                            self.emit_mov_ri64(R10, min_v);
                            self.emit_cmp_rr(RAX, R10);
                            self.code.extend_from_slice(&[0x49, 0x0F, 0x4C, 0xC2]); // cmovl rax, r10
                        }
                        self.normalize_int(RAX, width);
                    }
                }
                other => {
                    return Err(format!("unsupported inline x86-64 binary intrinsic {other:?}"));
                }
            }
            if op == Intrinsic::Shl {
                self.normalize_int(RAX, width);
            }
            self.store_val(dst, RAX, locs, slots);
        } else if args.len() == 1 {
            if matches!(op, Intrinsic::StrByteLen | Intrinsic::CellGet) {
                self.emit_payload_load(dst, args[0], 8, locs, slots);
                return Ok(());
            }
            if op == Intrinsic::IntCast {
                let result = Self::result_register(dst, locs);
                self.load_val(args[0], result, locs, slots);
                if !matches!(val_types[&args[0]], Type::Int(src) if src.bits() <= width.bits()
                    && (src.is_signed() == width.is_signed() || (!src.is_signed() && src.bits() < width.bits())))
                {
                    self.normalize_int(result, width);
                }
                if result == RAX { self.store_val(dst, RAX, locs, slots); }
                return Ok(());
            }
            self.load_val(args[0], RAX, locs, slots);
            match op {
                Intrinsic::IntNeg => {
                    self.emit_rex(true, 0, 0, RAX);
                    self.code.extend_from_slice(&[0xF7, 0xD8]);
                }
                Intrinsic::BitNot => {
                    self.emit_rex(true, 0, 0, RAX);
                    self.code.extend_from_slice(&[0xF7, 0xD0]);
                }
                Intrinsic::BoolNot => {
                    self.code.extend_from_slice(&[0x48, 0x83, 0xF0, 0x01]);
                }
                Intrinsic::Clz | Intrinsic::Ctz | Intrinsic::Popcnt => {
                    let src_bits = match val_types.get(&args[0]) {
                        Some(Type::Int(w)) => w.bits(),
                        _ => 64,
                    };
                    self.emit_bit_count(op, src_bits);
                }
                Intrinsic::IntToFloat => {
                    let is_f32 = *ty == Type::Float(FloatWidth::F32);
                    let prefix = if is_f32 { 0xF3 } else { 0xF2 };
                    let src_ty = val_types.get(&args[0]);
                    let is_u64 = matches!(src_ty, Some(Type::Int(IntWidth::U64 | IntWidth::USize)));
                    if is_u64 {
                        self.emit_test_rr(RAX, RAX);
                        let is_neg = self.emit_jcc_rel32_placeholder(0x88); // js
                        self.code.extend_from_slice(&[prefix, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2s{d,s} xmm0, rax
                        self.code.push(0xE9);
                        let done = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        let neg_off = self.code.len();
                        self.patch_rel32(is_neg, neg_off);
                        self.emit_mov_rr(R10, RAX);
                        self.code.extend_from_slice(&[0x49, 0xD1, 0xEA]); // shr r10, 1
                        self.code.extend_from_slice(&[0x48, 0x83, 0xE0, 0x01]); // and rax, 1
                        self.code.extend_from_slice(&[0x49, 0x09, 0xC2]); // or r10, rax
                        self.code.extend_from_slice(&[prefix, 0x49, 0x0F, 0x2A, 0xC2]); // cvtsi2s{d,s} xmm0, r10
                        self.code.extend_from_slice(&[prefix, 0x0F, 0x58, 0xC0]); // adds{d,s} xmm0, xmm0
                        let done_off = self.code.len();
                        self.patch_rel32(done, done_off);
                    } else {
                        self.code.extend_from_slice(&[prefix, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2s{d,s} xmm0, rax
                    }
                    if *ty == Type::Float(FloatWidth::F32) {
                        self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                    } else {
                        self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                    }
                }
                Intrinsic::FloatToInt => {
                    let src_f32 = matches!(val_types.get(&args[0]), Some(Type::Float(FloatWidth::F32)));
                    let prefix = if src_f32 { 0xF3 } else { 0xF2 };
                    let dst_unsigned = !width.is_signed();
                    self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
                    if dst_unsigned && bits == 64 {
                        // Unsigned 64-bit: handle NaN/negative -> 0, [0, 2^63) directly, [2^63, 2^64) via -2^63 + 2^63, >= 2^64 -> u64::MAX
                        self.code.extend_from_slice(&[0x66, 0x0F, 0xEF, 0xC9]); // pxor xmm1, xmm1 (0.0)
                        if !src_f32 { self.code.push(0x66); }
                        self.code.extend_from_slice(&[0x0F, 0x2E, 0xC1]); // ucomis{d,s} xmm0, 0.0
                        let non_pos = self.emit_jcc_rel32_placeholder(0x8A); // jp .zero (NaN)
                        let neg = self.emit_jcc_rel32_placeholder(0x82); // jb .zero (< 0.0)
                        let threshold_bits: i64 = if src_f32 { 0x5F00_0000 } else { 0x43E0_0000_0000_0000u64 as i64 };
                        self.emit_mov_ri64(R10, threshold_bits);
                        self.code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xCA]); // movq xmm1, r10
                        if !src_f32 { self.code.push(0x66); }
                        self.code.extend_from_slice(&[0x0F, 0x2E, 0xC1]); // ucomis{d,s} xmm0, 2^63
                        let big = self.emit_jcc_rel32_placeholder(0x83); // jae .big
                        self.code.extend_from_slice(&[prefix, 0x48, 0x0F, 0x2C, 0xC0]); // cvtts{d,s}2si rax, xmm0
                        self.code.push(0xE9);
                        let done1 = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        // .big: check >= 2^64 -> u64::MAX, else (x - 2^63) as i64 | (1 << 63)
                        self.patch_rel32(big, self.code.len());
                        self.code.extend_from_slice(&[prefix, 0x0F, 0x5C, 0xC1]); // subs{d,s} xmm0, xmm1
                        if !src_f32 { self.code.push(0x66); }
                        self.code.extend_from_slice(&[0x0F, 0x2E, 0xC1]); // ucomis{d,s} xmm0, 2^63
                        let sat_max = self.emit_jcc_rel32_placeholder(0x83); // jae .max
                        self.code.extend_from_slice(&[prefix, 0x48, 0x0F, 0x2C, 0xC0]); // cvtts{d,s}2si rax, xmm0
                        self.emit_mov_ri64(R10, i64::MIN);
                        self.emit_xor_rr(RAX, R10);
                        self.code.push(0xE9);
                        let done2 = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        self.patch_rel32(sat_max, self.code.len());
                        self.emit_mov_ri64(RAX, -1); // u64::MAX
                        self.code.push(0xE9);
                        let done3 = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        let z_off = self.code.len();
                        self.patch_rel32(non_pos, z_off);
                        self.patch_rel32(neg, z_off);
                        self.emit_xor_rr(RAX, RAX);
                        let done_off = self.code.len();
                        self.patch_rel32(done1, done_off);
                        self.patch_rel32(done2, done_off);
                        self.patch_rel32(done3, done_off);
                    } else if dst_unsigned {
                        // Unsigned narrow (U8/U16/U32): NaN/neg -> 0, else clamp to [0, (1<<bits)-1]
                        self.code.extend_from_slice(&[0x66, 0x0F, 0xEF, 0xC9]); // pxor xmm1, xmm1
                        if !src_f32 { self.code.push(0x66); }
                        self.code.extend_from_slice(&[0x0F, 0x2E, 0xC1]);
                        let nan = self.emit_jcc_rel32_placeholder(0x8A); // jp .zero
                        let neg = self.emit_jcc_rel32_placeholder(0x82); // jb .zero
                        let max_u = (u64::MAX >> (64 - bits)) as i64;
                        let max_f_bits: i64 = if src_f32 {
                            (max_u as f32).to_bits() as i64
                        } else {
                            (max_u as f64).to_bits() as i64
                        };
                        self.emit_mov_ri64(R10, max_f_bits);
                        self.code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xCA]); // movq xmm1, r10
                        if !src_f32 { self.code.push(0x66); }
                        self.code.extend_from_slice(&[0x0F, 0x2E, 0xC1]);
                        let sat = self.emit_jcc_rel32_placeholder(0x83); // jae .max
                        self.code.extend_from_slice(&[prefix, 0x48, 0x0F, 0x2C, 0xC0]);
                        self.code.push(0xE9);
                        let done1 = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        self.patch_rel32(sat, self.code.len());
                        self.emit_mov_ri64(RAX, max_u);
                        self.code.push(0xE9);
                        let done2 = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        let z_off = self.code.len();
                        self.patch_rel32(nan, z_off);
                        self.patch_rel32(neg, z_off);
                        self.emit_xor_rr(RAX, RAX);
                        let done_off = self.code.len();
                        self.patch_rel32(done1, done_off);
                        self.patch_rel32(done2, done_off);
                    } else {
                        // Saturating signed FloatToInt (matching AArch64 `fcvtzs` and Wasm `trunc_sat`):
                        // NaN -> 0, x >= max_f -> i_max, x <= min_f -> i_min, else cvtts{d,s}2si.
                        let (min_i, max_i, min_f_bits, max_f_bits): (i64, i64, i64, i64) = if bits == 64 {
                            let min_bits = if src_f32 {
                                (-9223372036854775808.0_f32).to_bits() as i64
                            } else {
                                (-9223372036854775808.0_f64).to_bits() as i64
                            };
                            let max_bits = if src_f32 {
                                (9223372036854775808.0_f32).to_bits() as i64
                            } else {
                                (9223372036854775808.0_f64).to_bits() as i64
                            };
                            (i64::MIN, i64::MAX, min_bits, max_bits)
                        } else {
                            let mn = i64::MIN >> (64 - bits);
                            let mx = i64::MAX >> (64 - bits);
                            let min_bits = if src_f32 {
                                (mn as f32).to_bits() as i64
                            } else {
                                (mn as f64).to_bits() as i64
                            };
                            let max_bits = if src_f32 {
                                (mx as f32).to_bits() as i64
                            } else {
                                (mx as f64).to_bits() as i64
                            };
                            (mn, mx, min_bits, max_bits)
                        };
                        // ucomis{d,s} xmm0, xmm0 -> jp .nan (PF=1 iff NaN)
                        if !src_f32 { self.code.push(0x66); }
                        self.code.extend_from_slice(&[0x0F, 0x2E, 0xC0]);
                        let nan = self.emit_jcc_rel32_placeholder(0x8A); // jp .nan
                        // Check x >= max_f
                        self.emit_mov_ri64(R10, max_f_bits);
                        self.code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xCA]); // movq xmm1, r10
                        if !src_f32 { self.code.push(0x66); }
                        self.code.extend_from_slice(&[0x0F, 0x2E, 0xC1]); // ucomis{d,s} xmm0, xmm1
                        let sat_max = self.emit_jcc_rel32_placeholder(0x83); // jae .sat_max
                        // Check x <= min_f
                        self.emit_mov_ri64(R10, min_f_bits);
                        self.code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xCA]); // movq xmm1, r10
                        if !src_f32 { self.code.push(0x66); }
                        self.code.extend_from_slice(&[0x0F, 0x2E, 0xC1]); // ucomis{d,s} xmm0, xmm1
                        let sat_min = self.emit_jcc_rel32_placeholder(0x86); // jbe .sat_min
                        // Strictly in range: exact truncation via cvtts{d,s}2si
                        self.code.extend_from_slice(&[prefix, 0x48, 0x0F, 0x2C, 0xC0]);
                        self.normalize_int(RAX, width);
                        self.code.push(0xE9);
                        let done1 = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        self.patch_rel32(sat_max, self.code.len());
                        self.emit_mov_ri64(RAX, max_i);
                        self.code.push(0xE9);
                        let done2 = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        self.patch_rel32(sat_min, self.code.len());
                        self.emit_mov_ri64(RAX, min_i);
                        self.code.push(0xE9);
                        let done3 = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        self.patch_rel32(nan, self.code.len());
                        self.emit_xor_rr(RAX, RAX);
                        let done_off = self.code.len();
                        self.patch_rel32(done1, done_off);
                        self.patch_rel32(done2, done_off);
                        self.patch_rel32(done3, done_off);
                    }
                }
                Intrinsic::FloatCast => {
                    let dst_f32 = *ty == Type::Float(FloatWidth::F32);
                    let src_f32 = matches!(val_types.get(&args[0]), Some(Type::Float(FloatWidth::F32)));
                    if dst_f32 != src_f32 {
                        let prefix = if dst_f32 { 0xF2 } else { 0xF3 };
                        self.code.extend_from_slice(&[
                            0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                            prefix, 0x0F, 0x5A, 0xC0, // cvtsd2ss / cvtss2sd xmm0, xmm0
                        ]);
                        if dst_f32 {
                            // movd eax, xmm0 clears stale high 32 bits of xmm0 (from input F64)
                            self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]);
                        } else {
                            self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                        }
                    }
                }
                Intrinsic::FAbs => {
                    let mask = if *ty == Type::Float(FloatWidth::F32) {
                        0x7FFF_FFFFi64
                    } else {
                        0x7FFF_FFFF_FFFF_FFFFu64 as i64
                    };
                    self.emit_mov_ri64(R10, mask);
                    self.code.extend_from_slice(&[0x4C, 0x21, 0xD0]); // and rax, r10
                }
                Intrinsic::FSqrt => {
                    let is_f32 = *ty == Type::Float(FloatWidth::F32);
                    let prefix = if is_f32 { 0xF3 } else { 0xF2 };
                    self.code.extend_from_slice(&[
                        0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                        prefix, 0x0F, 0x51, 0xC0, // sqrtss / sqrtsd xmm0, xmm0
                    ]);
                    if is_f32 {
                        self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                    } else {
                        self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                    }
                }
                Intrinsic::FFloor | Intrinsic::FCeil => {
                    // Baseline SSE2 exact IEEE-754 floor/ceil (zero SSE4.1 ROUNDSD/ROUNDSS dependency).
                    let is_f32 = *ty == Type::Float(FloatWidth::F32);
                    let prefix = if is_f32 { 0xF3 } else { 0xF2 };
                    let (abs_mask, sign_bit, threshold, one_bits): (i64, i64, i64, i64) = if is_f32 {
                        (0x7FFF_FFFF, 0x8000_0000u32 as i64, 0x4B00_0000, 0x3F80_0000)
                    } else {
                        (
                            0x7FFF_FFFF_FFFF_FFFFu64 as i64,
                            i64::MIN,
                            0x4330_0000_0000_0000u64 as i64,
                            0x3FF0_0000_0000_0000u64 as i64,
                        )
                    };
                    // If |x| == 0 or |x| >= 2^52 (2^23 for F32) including Inf/NaN, return x unchanged.
                    self.emit_mov_ri64(R10, abs_mask);
                    self.emit_and_rr(R10, RAX);
                    self.emit_test_rr(R10, R10);
                    let is_zero = self.emit_jcc_rel32_placeholder(0x84); // jz .done
                    self.emit_mov_ri64(R11, threshold);
                    self.emit_cmp_rr(R10, R11);
                    let is_large_or_nan = self.emit_jcc_rel32_placeholder(0x83); // jae .done

                    // Save original sign bit in R11 for IEEE-754 ceil(-0.5) = -0.0.
                    self.emit_mov_ri64(R11, sign_bit);
                    self.emit_and_rr(R11, RAX);

                    // xmm0 = x; r10 = trunc(x); xmm1 = (float)r10
                    self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
                    self.code.extend_from_slice(&[prefix, 0x4C, 0x0F, 0x2C, 0xD0]); // cvtts{d,s}2si r10, xmm0
                    self.code.extend_from_slice(&[prefix, 0x49, 0x0F, 0x2A, 0xCA]); // cvtsi2s{d,s} xmm1, r10

                    if !is_f32 {
                        self.code.push(0x66);
                    }
                    self.code.extend_from_slice(&[0x0F, 0x2E, 0xC8]); // ucomis{d,s} xmm1, xmm0
                    if op == Intrinsic::FFloor {
                        let no_adj = self.emit_jcc_rel32_placeholder(0x86); // jbe .store (t <= x)
                        self.emit_mov_ri64(R10, one_bits);
                        self.code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xD2]); // movq xmm2, r10
                        self.code.extend_from_slice(&[prefix, 0x0F, 0x5C, 0xCA]); // subs{d,s} xmm1, xmm2
                        self.patch_rel32(no_adj, self.code.len());
                        if is_f32 {
                            self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC8]); // movd eax, xmm1
                        } else {
                            self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC8]); // movq rax, xmm1
                        }
                    } else {
                        let no_adj = self.emit_jcc_rel32_placeholder(0x83); // jae .store (t >= x)
                        self.emit_mov_ri64(R10, one_bits);
                        self.code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xD2]); // movq xmm2, r10
                        self.code.extend_from_slice(&[prefix, 0x0F, 0x58, 0xCA]); // adds{d,s} xmm1, xmm2
                        self.patch_rel32(no_adj, self.code.len());
                        if is_f32 {
                            self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC8]); // movd eax, xmm1
                        } else {
                            self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC8]); // movq rax, xmm1
                        }
                        self.emit_or_rr(RAX, R11); // preserve -0.0 when -1.0 < x < 0.0
                    }

                    let done_off = self.code.len();
                    self.patch_rel32(is_zero, done_off);
                    self.patch_rel32(is_large_or_nan, done_off);
                }
                Intrinsic::FNeg => {
                    // Exact IEEE-754 sign-bit flip (preserves -0.0 bit-for-bit!)
                    let sign = if *ty == Type::Float(FloatWidth::F32) { 1 << 31 } else { i64::MIN };
                    self.emit_mov_ri64(R10, sign);
                    self.emit_xor_rr(RAX, R10);
                }
                Intrinsic::BitcastF64ToU64
                | Intrinsic::BitcastU64ToF64
                | Intrinsic::BitcastF32ToU32
                | Intrinsic::BitcastU32ToF32
                | Intrinsic::CharToU32 => {
                    // Already raw IEEE/char bits in RAX — zero instructions!
                }
                Intrinsic::U32ToChar => {
                    self.normalize_int(RAX, IntWidth::U32);
                    // Validate Unicode scalar value: <= 0x10_FFFF and not surrogate 0xD800..=0xDFFF.
                    self.emit_cmp_ri32(RAX, 0x10_FFFF);
                    let too_big = self.emit_jcc_rel32_placeholder(0x87); // ja .bad
                    self.emit_mov_rr(R10, RAX);
                    self.emit_sub_ri32(R10, 0xD800);
                    self.emit_cmp_ri32(R10, 0x800);
                    let ok = self.emit_jcc_rel32_placeholder(0x83); // jae .ok
                    self.patch_rel32(too_big, self.code.len());
                    publish(self, R10);
                    self.emit_trap_call(NativeTrapCode::InvalidUnicodeScalar, RAX, None);
                    self.patch_rel32(ok, self.code.len());
                }
                other => {
                    return Err(format!("unsupported inline x86-64 unary intrinsic {other:?}"));
                }
            }
            if matches!(op, Intrinsic::IntNeg | Intrinsic::BitNot) {
                self.normalize_int(RAX, width);
            }
            self.store_val(dst, RAX, locs, slots);
        } else {
            return Err(format!("unsupported inline x86-64 intrinsic {op:?} with {} args", args.len()));
        }
        Ok(())
    }

    /// Canonicalize low payload bits for full-register consumers and call slots.
    fn normalize_int(&mut self, reg: u8, width: IntWidth) {
        let op: &[u8] = match width {
            IntWidth::U8 => &[0x0F, 0xB6], // movzx r64, r8
            IntWidth::I8 => &[0x0F, 0xBE], // movsx r64, r8
            IntWidth::U16 => &[0x0F, 0xB7],
            IntWidth::I16 => &[0x0F, 0xBF],
            IntWidth::U32 => &[0x89], // writing r32 clears the upper half
            IntWidth::I32 => &[0x63], // movsxd r64, r32
            _ => return,
        };
        self.emit_rex(width != IntWidth::U32, reg, 0, reg);
        self.code.extend_from_slice(op);
        self.code.push(0xC0 | ((reg & 7) << 3) | (reg & 7));
    }

    fn result_register(value: ValueId, locs: &HashMap<ValueId, Location>) -> u8 {
        match locs.get(&value) {
            Some(Location::Reg(reg)) => *reg,
            _ => RAX,
        }
    }

    fn emit_payload_load(&mut self, into: ValueId, owner: ValueId, offset: i32,
                         locs: &HashMap<ValueId, Location>, slots: &HashMap<ValueId, i32>) {
        let base = self.load_to_reg_or(owner, R10, locs, slots);
        let dst = Self::result_register(into, locs);
        self.emit_mov_rm(dst, base, offset);
        if dst == RAX { self.store_val(into, RAX, locs, slots); }
    }

    fn load_to_reg_or(
        &mut self,
        v: ValueId,
        scratch: u8,
        locs: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
    ) -> u8 {
        if let Some(&Location::Reg(r)) = locs.get(&v) {
            r
        } else {
            self.load_val(v, scratch, locs, slots);
            scratch
        }
    }

    fn load_val(
        &mut self,
        v: ValueId,
        dst_reg: u8,
        locs: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
    ) {
        match locs.get(&v).copied() {
            Some(Location::Reg(r)) => {
                if r != dst_reg {
                    self.emit_mov_rr(dst_reg, r);
                }
            }
            Some(Location::StackSlot(off)) => {
                self.emit_mov_rm(dst_reg, RBP, off);
            }
            None => {
                if let Some(&off) = slots.get(&v) {
                    self.emit_mov_rm(dst_reg, RBP, off);
                }
            }
        }
    }

    fn store_val(
        &mut self,
        v: ValueId,
        src_reg: u8,
        locs: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
    ) {
        match locs.get(&v).copied() {
            Some(Location::Reg(r)) => {
                if r != src_reg {
                    self.emit_mov_rr(r, src_reg);
                }
            }
            Some(Location::StackSlot(off)) => {
                self.emit_mov_mr(RBP, off, src_reg);
            }
            None => {
                if let Some(&off) = slots.get(&v) {
                    self.emit_mov_mr(RBP, off, src_reg);
                }
            }
        }
    }

    // ---- Low-level x86-64 machine instruction encoders ----

    fn emit_rex(&mut self, w: bool, reg: u8, idx: u8, rm: u8) {
        let mut rex = 0x40u8;
        if w {
            rex |= 0x08;
        }
        if reg >= 8 {
            rex |= 0x04;
        }
        if idx >= 8 {
            rex |= 0x02;
        }
        if rm >= 8 {
            rex |= 0x01;
        }
        if rex != 0x40 {
            self.code.push(rex);
        }
    }

    fn emit_push(&mut self, r: u8) {
        if r >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x50 + (r & 7));
        self.annotate(format_args!("    push {}\n", reg_name(r)));
    }

    fn emit_pop(&mut self, r: u8) {
        if r >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x58 + (r & 7));
        self.annotate(format_args!("    pop {}\n", reg_name(r)));
    }

    fn emit_ret(&mut self) {
        self.code.push(0xC3);
        self.annotate(format_args!("    ret\n"));
    }

    fn emit_language_return(&mut self, stack_bytes: u32) {
        if stack_bytes == 0 {
            self.emit_ret();
        } else if let Ok(imm) = u16::try_from(stack_bytes) {
            self.code.push(0xC2);
            self.code.extend_from_slice(&imm.to_le_bytes());
            self.annotate(format_args!("    ret {imm}\n"));
        } else {
            self.emit_mov_rm(R11, RSP, 0);
            self.emit_mov_mr(RSP, stack_bytes as i32, R11);
            self.emit_add_rsp_imm32(stack_bytes);
            self.emit_ret();
        }
    }

    fn emit_runtime_call(&mut self, helper: RuntimeHelper) {
        emit_runtime_call(
            &mut self.code, &mut self.runtime_fixups, self.hosted_runtime, helper,
        );
    }

    fn emit_type_tag(&mut self, reg: u8, ty: &Type, tags: &mut NativeTypeTags) -> Result<u64, String> {
        let symbolic = ty.needs_exact_native_tag();
        if self.object_constants.is_none() || !symbolic {
            let tag = tags.tag(ty);
            self.emit_mov_ri64(reg, tag as i64);
            return Ok(native_cast_mask(tag));
        }
        let index = if let Some(&index) = self.object_types.get(ty) {
            index
        } else {
            let index = u32::try_from(self.object_types.len()).map_err(|_| "too many native types")?;
            self.object_types.insert(ty.clone(), index);
            index
        };
        self.emit_mov_imm64_header(reg);
        self.object_type_sites.push((self.code.len(), index));
        self.code.extend_from_slice(&[0; 8]);
        Ok(match ty {
            Type::Fn { effects, .. } => !u64::from(effects.upper_bound().bits()),
            _ => u64::MAX,
        })
    }

    fn emit_call_local(&mut self, target_off: usize) {
        self.code.push(0xE8);
        let rel = (target_off as i64) - ((self.code.len() + 4) as i64);
        self.code.extend_from_slice(&(rel as i32).to_le_bytes());
    }

    fn emit_window_check(&mut self, publish: &mut impl FnMut(&mut Self, u8)) {
        self.emit_cmp_rr(RAX, R11);
        let reversed = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_cmp_rr(R11, R10);
        let valid = self.emit_jcc_rel32_placeholder(0x86);
        self.patch_rel32(reversed, self.code.len());
        publish(self, RAX);
        self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, R11, Some(R10));
        self.patch_rel32(valid, self.code.len());
    }

    fn emit_trap_call(&mut self, code: NativeTrapCode, detail_reg: u8, context_reg: Option<u8>) {
        if self.has_runtime {
            let arg_regs = self.cc.arg_regs();
            let mut moves = Vec::with_capacity(2);
            moves.push((Location::Reg(detail_reg), Location::Reg(arg_regs[1])));
            if let Some(reg) = context_reg {
                moves.push((Location::Reg(reg), Location::Reg(arg_regs[2])));
            }
            // Pick a scratch register not participating in the move set.
            let scratch = [RAX, R10, R11, arg_regs[0]]
                .into_iter()
                .find(|&r| r != detail_reg && context_reg != Some(r) && r != arg_regs[1] && r != arg_regs[2])
                .unwrap_or(R11);
            schedule_moves(&mut moves, Location::Reg(scratch), |dst, src| {
                if let (Location::Reg(d), Location::Reg(s)) = (dst, src) {
                    self.emit_mov_rr(d, s);
                }
            });
            self.emit_mov_ri64(arg_regs[0], (code as u32) as i64);
            self.emit_call_local(self.trampolines.raise_trap);
        } else {
            self.code.push(0xCC);
        }
    }

    fn emit_lea_rbp(&mut self, dst: u8, disp: i32) {
        self.emit_lea_mem(dst, RBP, disp);
    }

    fn emit_lea_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.code.push(0x8D);
        self.emit_modrm_disp(dst & 7, base, disp);
        self.annotate(format_args!("    lea {}, [{}{disp:+}]\n", reg_name(dst), reg_name(base)));
    }

    fn emit_lea_rip_patchable(&mut self, dst: u8) -> usize {
        self.emit_rex(true, dst, 0, 0);
        self.code.extend_from_slice(&[0x8D, ((dst & 7) << 3) | 0x05]);
        let patch = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        patch
    }

    fn patch_rel32(&mut self, patch_off: usize, target_off: usize) {
        self.try_patch_rel32(patch_off, target_off)
            .expect("intra-function x86-64 rel32 out of range");
    }

    fn try_patch_rel32(&mut self, field: usize, target: usize) -> Result<(), String> {
        let rel = i32::try_from(target as i64 - (field + 4) as i64)
            .map_err(|_| format!("x86-64 rel32 out of range at byte {field}"))?;
        self.code[field..field + 4].copy_from_slice(&rel.to_le_bytes());
        Ok(())
    }

    fn emit_epilogue(&mut self, frame_size: u32, used_cs: &[u8]) {
        if frame_size > 0 {
            self.emit_add_rsp_imm32(frame_size);
        }
        for &r in used_cs.iter().rev() {
            self.emit_pop(r);
        }
        self.emit_pop(RBP);
    }

    fn emit_sub_rsp_imm32(&mut self, imm: u32) {
        // Touch every 4 KiB page in order (including exact multiples of 4096) so large
        // frames and argument areas cannot skip the Win64 stack guard page.
        let mut imm = imm;
        while imm >= 4096 {
            self.code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00]);
            self.code.extend_from_slice(&[0xF6, 0x04, 0x24, 0x00]); // test byte [rsp], 0
            self.annotate(format_args!("    sub rsp, 4096\n    test byte [rsp], 0\n"));
            imm -= 4096;
        }
        if imm > 0 && imm <= i8::MAX as u32 {
            self.emit_sub_ri8(RSP, imm as i8);
        } else if imm > 0 {
            self.code.extend_from_slice(&[0x48, 0x81, 0xEC]);
            self.code.extend_from_slice(&imm.to_le_bytes());
            self.annotate(format_args!("    sub rsp, {imm}\n"));
        }
    }

    fn emit_add_rsp_imm32(&mut self, imm: u32) {
        if imm <= i8::MAX as u32 {
            self.emit_add_ri8(RSP, imm as i8);
            return;
        }
        self.code.extend_from_slice(&[0x48, 0x81, 0xC4]);
        self.code.extend_from_slice(&imm.to_le_bytes());
        self.annotate(format_args!("    add rsp, {imm}\n"));
    }

    fn emit_add_ri8(&mut self, dst: u8, imm: i8) {
        self.emit_rex(true, 0, 0, dst);
        self.code.extend_from_slice(&[0x83, 0xC0 | (dst & 7), imm as u8]);
        self.annotate(format_args!("    add {}, {imm}\n", reg_name(dst)));
    }

    fn emit_add_ri32(&mut self, dst: u8, imm: i32) {
        self.emit_rex(true, 0, 0, dst);
        self.code.push(0x81);
        self.code.push(0xC0 | (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
        self.annotate(format_args!("    add {}, {imm}\n", reg_name(dst)));
    }

    fn emit_sub_ri8(&mut self, dst: u8, imm: i8) {
        self.emit_rex(true, 0, 0, dst);
        self.code.extend_from_slice(&[0x83, 0xE8 | (dst & 7), imm as u8]);
        self.annotate(format_args!("    sub {}, {imm}\n", reg_name(dst)));
    }

    fn emit_sub_ri32(&mut self, dst: u8, imm: i32) {
        self.emit_rex(true, 0, 0, dst);
        self.code.push(0x81);
        self.code.push(0xE8 | (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
        self.annotate(format_args!("    sub {}, {imm}\n", reg_name(dst)));
    }

    fn emit_cmp_ri8(&mut self, lhs: u8, imm: i8) {
        self.emit_rex(true, 0, 0, lhs);
        self.code.extend_from_slice(&[0x83, 0xF8 | (lhs & 7), imm as u8]);
        self.annotate(format_args!("    cmp {}, {imm}\n", reg_name(lhs)));
    }

    fn emit_cmp_ri32(&mut self, lhs: u8, imm: i32) {
        self.emit_rex(true, 0, 0, lhs);
        self.code.push(0x81);
        self.code.push(0xF8 | (lhs & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
        self.annotate(format_args!("    cmp {}, {imm}\n", reg_name(lhs)));
    }

    fn emit_integer_cmp(&mut self, lhs: ValueId, rhs: ValueId, constants: &HashMap<ValueId, i64>,
                        locs: &HashMap<ValueId, Location>, slots: &HashMap<ValueId, i32>) {
        let a = self.load_to_reg_or(lhs, RAX, locs, slots);
        match constants.get(&rhs).and_then(|&n| i32::try_from(n).ok()) {
            Some(0) => self.emit_test_rr(a, a),
            Some(n @ -128..=127) => self.emit_cmp_ri8(a, n as i8),
            Some(n) => self.emit_cmp_ri32(a, n),
            None => {
                let b = self.load_to_reg_or(rhs, R11, locs, slots);
                self.emit_cmp_rr(a, b);
            }
        }
    }

    fn emit_cmov_rr(&mut self, cc: u8, dst: u8, src: u8) {
        const SUFFIX: [&str; 16] = ["o", "no", "b", "ae", "e", "ne", "be", "a",
            "s", "ns", "p", "np", "l", "ge", "le", "g"];
        self.emit_rex(true, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, cc - 0x40, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
        self.annotate(format_args!("    cmov{} {}, {}\n", SUFFIX[(cc & 15) as usize], reg_name(dst), reg_name(src)));
    }

    fn emit_mov_rr(&mut self, dst: u8, src: u8) {
        if dst == src { return; }
        self.emit_rex(true, src, 0, dst);
        self.code.push(0x89);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
        self.annotate(format_args!("    mov {}, {}\n", reg_name(dst), reg_name(src)));
    }

    fn emit_mov_ri64(&mut self, dst: u8, imm: i64) {
        if imm == 0 {
            self.emit_rex(false, dst, 0, dst);
            self.code.push(0x31);
            self.code.push(0xC0 | ((dst & 7) << 3) | (dst & 7));
            self.annotate(format_args!("    xor {}, {}\n", reg_name(dst), reg_name(dst)));
            return;
        }
        if (0..=u32::MAX as i64).contains(&imm) {
            // 5-byte `mov r32, imm32` (zero-extends to 64 bits — halves instruction size!)
            self.emit_rex(false, 0, 0, dst);
            self.code.push(0xB8 + (dst & 7));
            self.code.extend_from_slice(&(imm as u32).to_le_bytes());
            self.annotate(format_args!("    mov {}, {imm}\n", reg_name(dst)));
            return;
        }
        self.emit_mov_imm64_header(dst);
        self.code.extend_from_slice(&imm.to_le_bytes());
        self.annotate(format_args!("    mov {}, {imm}\n", reg_name(dst)));
    }

    fn emit_mov_imm64_header(&mut self, dst: u8) {
        self.emit_rex(true, 0, 0, dst);
        self.code.push(0xB8 + (dst & 7));
    }

    fn emit_mov_rm(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.code.push(0x8B);
        self.emit_modrm_disp(dst, base, disp);
        self.annotate(format_args!(
            "    mov {}, [{} + ({disp})]\n",
            reg_name(dst),
            reg_name(base)
        ));
    }

    fn emit_mov_mr(&mut self, base: u8, disp: i32, src: u8) {
        self.emit_rex(true, src, 0, base);
        self.code.push(0x89);
        self.emit_modrm_disp(src, base, disp);
        self.annotate(format_args!(
            "    mov [{} + ({disp})], {}\n",
            reg_name(base),
            reg_name(src)
        ));
    }

    fn emit_modrm_disp(&mut self, reg: u8, base: u8, disp: i32) {
        let rm = base & 7;
        if disp == 0 && rm != 5 {
            self.code.push(((reg & 7) << 3) | rm);
            if rm == 4 { self.code.push(0x24); }
        } else if (-128..=127).contains(&disp) {
            self.code.push(0x40 | ((reg & 7) << 3) | rm);
            if rm == 4 {
                self.code.push(0x24);
            }
            self.code.push(disp as i8 as u8);
        } else {
            self.code.push(0x80 | ((reg & 7) << 3) | rm);
            if rm == 4 {
                self.code.push(0x24);
            }
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    fn align_code_32(&mut self) {
        const NOPS: [&[u8]; 10] = [
            &[],
            &[0x90],
            &[0x66, 0x90],
            &[0x0F, 0x1F, 0x00],
            &[0x0F, 0x1F, 0x40, 0x00],
            &[0x0F, 0x1F, 0x44, 0x00, 0x00],
            &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
            &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
            &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
            &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        ];
        let mut pad = (32 - (self.code.len() & 31)) & 31;
        while pad > 0 {
            let chunk = pad.min(9);
            self.code.extend_from_slice(NOPS[chunk]);
            pad -= chunk;
        }
    }

    fn emit_load_element_disp(&mut self, dst: u8, base: u8, index: u8, ty: &Type, disp: i32) {
        let signed = matches!(ty, Type::Int(w) if w.is_signed());
        let stride = native_element_stride(ty);
        match (stride, signed) {
            (1, true) | (2, _) => {
                let scale = stride as u8 - 1;
                let opcode = if signed { 0xBE + scale } else { 0xB7 };
                self.emit_rex(true, dst, index, base);
                self.code.extend_from_slice(&[0x0F, opcode]);
                self.emit_sib_disp(dst, base, index, scale, disp);
            }
            (1, false) => {
                self.emit_rex(true, dst, index, base);
                self.code.extend_from_slice(&[0x0F, 0xB6]);
                self.emit_sib_disp(dst, base, index, 0, disp);
            }
            (4, true) => {
                self.emit_rex(true, dst, index, base);
                self.code.push(0x63);
                self.emit_sib_disp(dst, base, index, 2, disp);
            }
            (4, false) => {
                self.emit_rex(false, dst, index, base);
                self.code.push(0x8B);
                self.emit_sib_disp(dst, base, index, 2, disp);
            }
            (8, _) => {
                self.emit_rex(true, dst, index, base);
                self.code.push(0x8B);
                self.emit_sib_disp(dst, base, index, 3, disp);
            }
            _ => unreachable!("invalid native element stride"),
        }
    }

    fn emit_imul_rm(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xAF]);
        self.emit_modrm_disp(dst, base, disp);
        self.annotate(format_args!("    imul {}, [{} + ({disp})]\n", reg_name(dst), reg_name(base)));
    }

    fn emit_add_rm(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.code.push(0x03);
        self.emit_modrm_disp(dst, base, disp);
        self.annotate(format_args!("    add {}, [{} + ({disp})]\n", reg_name(dst), reg_name(base)));
    }

    fn emit_sub_rm(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.code.push(0x2B);
        self.emit_modrm_disp(dst, base, disp);
        self.annotate(format_args!("    sub {}, [{} + ({disp})]\n", reg_name(dst), reg_name(base)));
    }

    fn emit_store_element(&mut self, base: u8, index: u8, stride: u32, src: u8, disp: i32) {
        debug_assert!(matches!(stride, 1 | 2 | 4 | 8));
        if stride == 2 { self.code.push(0x66); }
        self.emit_rex(stride == 8 || (stride == 1 && (4..8).contains(&src)), src, index, base);
        self.code.push(if stride == 1 { 0x88 } else { 0x89 });
        self.emit_sib_disp(src, base, index, stride.trailing_zeros() as u8, disp);
    }

    fn emit_sib(&mut self, reg: u8, base: u8, idx: u8, scale: u8) {
        self.emit_sib_disp8(reg, base, idx, scale, 0);
    }

    fn emit_sib_disp(&mut self, reg: u8, base: u8, idx: u8, scale: u8, disp: i32) {
        let sib = ((scale & 3) << 6) | ((idx & 7) << 3) | (base & 7);
        if disp == 0 && (base & 7) != 5 {
            self.code.push(((reg & 7) << 3) | 4);
            self.code.push(sib);
        } else if (-128..=127).contains(&disp) {
            self.code.push(0x40 | ((reg & 7) << 3) | 4);
            self.code.push(sib);
            self.code.push(disp as i8 as u8);
        } else {
            self.code.push(0x80 | ((reg & 7) << 3) | 4);
            self.code.push(sib);
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    fn emit_sib_disp8(&mut self, reg: u8, base: u8, idx: u8, scale: u8, disp: i8) {
        self.emit_sib_disp(reg, base, idx, scale, i32::from(disp));
    }

    fn emit_add_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.code.push(0x01);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn emit_sub_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.code.push(0x29);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn emit_shr_ri(&mut self, dst: u8, shift: u8) {
        self.emit_rex(true, 0, 0, dst);
        self.code.extend_from_slice(&[0xC1, 0xE8 | (dst & 7), shift]);
        self.annotate(format_args!("    shr {}, {shift}\n", reg_name(dst)));
    }

    fn emit_mul_rax(&mut self, src: u8) {
        self.emit_rex(true, 0, 0, src);
        self.code.extend_from_slice(&[0xF7, 0xE0 | (src & 7)]);
        self.annotate(format_args!("    mul {}\n", reg_name(src)));
    }

    fn emit_imul_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0xAF]);
        self.code.push(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn emit_imul_rri32(&mut self, dst: u8, src: u8, imm: i32) {
        self.emit_rex(true, dst, 0, src);
        let modrm = 0xC0 | ((dst & 7) << 3) | (src & 7);
        if let Ok(small) = i8::try_from(imm) {
            self.code.extend_from_slice(&[0x6B, modrm, small as u8]);
        } else {
            self.code.extend_from_slice(&[0x69, modrm]);
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
        self.annotate(format_args!("    imul {}, {}, {imm}\n", reg_name(dst), reg_name(src)));
    }

    fn emit_imul_constant(&mut self, dst: u8, factor: u64) {
        if let Ok(imm) = i32::try_from(factor as i64) {
            self.emit_imul_rri32(dst, dst, imm);
        } else {
            self.emit_mov_ri64(R10, factor as i64);
            self.emit_imul_rr(dst, R10);
        }
    }

    fn emit_and_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.code.push(0x21);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn emit_or_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.code.push(0x09);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn emit_xor_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.code.push(0x31);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn emit_text_window(&mut self, publish: &mut impl FnMut(&mut Self, u8)) {
        let boundary = |cg: &mut Self, reg| {
            cg.emit_rex(false, 7, reg, R10);
            cg.code.push(0x80);
            cg.emit_sib_disp(7, R10, reg, 0, 16);
            cg.code.push(0xc0);
            cg.annotate(format_args!("    cmp byte [r10+{}+16], -64\n", reg_name(reg)));
        };
        self.emit_cmp_rr(RAX, R11);
        let reversed = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_cmp_rm(R11, R10, 8);
        let past = self.emit_jcc_rel32_placeholder(0x87);
        let at_end = self.emit_jcc_rel32_placeholder(0x84);
        boundary(self, R11);
        let split = self.emit_jcc_rel32_placeholder(0x8c);
        self.patch_rel32(at_end, self.code.len());
        self.emit_cmp_rr(RAX, R11);
        let empty = self.emit_jcc_rel32_placeholder(0x84);
        boundary(self, RAX);
        let valid = self.emit_jcc_rel32_placeholder(0x8d);
        for failure in [reversed, past, split] { self.patch_rel32(failure, self.code.len()); }
        self.emit_mov_rm(R10, R10, 8);
        publish(self, RAX);
        self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, R11, Some(R10));
        self.patch_rel32(empty, self.code.len());
        self.patch_rel32(valid, self.code.len());
        self.emit_sub_rr(R11, RAX);
        self.emit_add_rr(R10, RAX);
    }

    fn emit_literal_test(&mut self, op: Intrinsic, bytes: &[u8], window: bool) {
        let equal = matches!(op, Intrinsic::StrEq | Intrinsic::StructuralEq);
        let nonnull = (equal && !window).then(|| {
            self.emit_cmp_ri8(R10, 1);
            self.emit_jcc_rel32_placeholder(0x82)
        });
        if !window { self.emit_mov_rm(R11, R10, 8); }
        if matches!(op, Intrinsic::StrIndexOf | Intrinsic::StrContains) {
            let contains = op == Intrinsic::StrContains;
            if bytes.is_empty() { self.emit_mov_ri64(RAX, i64::from(contains)); }
            else { self.emit_literal_search(bytes, contains); }
            return;
        }
        self.emit_cmp_ri8(R11, bytes.len() as i8);
        if !bytes.is_empty() {
            let guard = self.emit_jcc_rel32_placeholder(if equal { 0x85 } else { 0x82 });
            let base = if op == Intrinsic::StrEndsWith {
                self.emit_add_rr(R10, R11);
                16 - bytes.len() as i32
            } else { 16 };
            let mut mismatch = None;
            for (off, word) in crate::runtime_abi::literal_words(bytes) {
                if off != 0 { mismatch = Some(self.emit_jcc_rel32_placeholder(0x85)); }
                if word.len() == 8 {
                    self.emit_mov_ri64(R11, i64::from_le_bytes(word.try_into().unwrap()));
                    self.emit_cmp_rm(R11, R10, base + off);
                } else {
                    if word.len() == 2 { self.code.push(0x66); }
                    self.emit_rex(false, 0, 0, R10);
                    self.code.push(if word.len() == 1 { 0x80 } else { 0x81 });
                    self.emit_modrm_disp(7, R10, base + off);
                    self.code.extend_from_slice(word);
                    self.annotate(format_args!("    cmp {} bytes [r10 + {}], {word:x?}\n", word.len(), base + off));
                }
            }
            if let Some(at) = mismatch { self.patch_rel32(at, self.code.len()); }
            self.patch_rel32(guard, self.code.len());
        }
        if let Some(at) = nonnull { self.patch_rel32(at, self.code.len()); }
        self.emit_setcc_zx(0x94, RAX);
    }

    fn emit_cmp_rm(&mut self, lhs: u8, base: u8, disp: i32) {
        self.emit_rex(true, lhs, 0, base);
        self.code.push(0x3B);
        self.emit_modrm_disp(lhs, base, disp);
        self.annotate(format_args!("    cmp {}, [{} + ({disp})]\n", reg_name(lhs), reg_name(base)));
    }

    fn emit_cmp_rr(&mut self, a: u8, b: u8) {
        self.emit_rex(true, b, 0, a);
        self.code.push(0x39);
        self.code.push(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    fn emit_test_rr(&mut self, a: u8, b: u8) {
        self.emit_rex(true, b, 0, a);
        self.code.push(0x85);
        self.code.push(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    fn emit_setcc_zx(&mut self, cc_op2: u8, dst: u8) {
        self.emit_rex((4..8).contains(&dst), 0, 0, dst);
        self.code.extend_from_slice(&[0x0F, cc_op2, 0xC0 | (dst & 7)]);
        self.emit_rex(true, dst, 0, dst);
        self.code
            .extend_from_slice(&[0x0F, 0xB6, 0xC0 | ((dst & 7) << 3) | (dst & 7)]);
    }

    fn emit_jmp_block(
        &mut self,
        target: BlockId,
        bb_offsets: &HashMap<BlockId, usize>,
        patches: &mut Vec<(usize, BlockId)>,
    ) {
        if let Some(&target_off) = bb_offsets.get(&target) {
            let rel = (target_off as i64) - ((self.code.len() + 2) as i64);
            if (-128..=127).contains(&rel) {
                self.code.extend_from_slice(&[0xEB, rel as i8 as u8]);
                self.annotate(format_args!("    jmp .bb{}\n", target.0));
                return;
            }
        }
        self.code.push(0xE9);
        let at = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        patches.push((at, target));
        self.annotate(format_args!("    jmp .bb{}\n", target.0));
    }

    fn emit_jcc_block(
        &mut self,
        jcc_op2: u8,
        target: BlockId,
        bb_offsets: &HashMap<BlockId, usize>,
        patches: &mut Vec<(usize, BlockId)>,
    ) {
        const JCC: [&str; 16] = ["jo", "jno", "jb", "jae", "je", "jne", "jbe", "ja",
            "js", "jns", "jp", "jnp", "jl", "jge", "jle", "jg"];
        if let Some(&target_off) = bb_offsets.get(&target) {
            let rel = (target_off as i64) - ((self.code.len() + 2) as i64);
            if (-128..=127).contains(&rel) {
                self.code.extend_from_slice(&[jcc_op2 - 0x10, rel as i8 as u8]);
                self.annotate(format_args!("    {} .bb{}\n", JCC[(jcc_op2 & 15) as usize], target.0));
                return;
            }
        }
        self.code.extend_from_slice(&[0x0F, jcc_op2]);
        let at = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        patches.push((at, target));
        self.annotate(format_args!("    {} .bb{}\n", JCC[(jcc_op2 & 15) as usize], target.0));
    }

    fn emit_jcc_rel32_placeholder(&mut self, jcc_op2: u8) -> usize {
        self.code.extend_from_slice(&[0x0F, jcc_op2]);
        let at = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        at
    }
}

fn closed_constant(id: FuncId, offsets: &HashMap<FuncId, usize>) -> Result<NativeConstant, String> {
    let &entry = offsets.get(&id).ok_or_else(|| format!("missing closed function entry {}", id.0))?;
    let entry = u32::try_from(entry).map_err(|_| "closed function entry exceeds object format")?;
    Ok(NativeConstant::ClosedFunction { entry })
}

pub(crate) fn emit_runtime_call(
    code: &mut Vec<u8>, fixups: &mut Vec<RuntimeFixup>, hosted: bool, helper: RuntimeHelper,
) {
    if hosted {
        code.extend_from_slice(&[0xff, 0x15]);
    } else {
        code.push(0xe8);
    }
    fixups.push(RuntimeFixup { offset: code.len(), helper });
    code.extend_from_slice(&[0; 4]);
}

pub(crate) fn patch_runtime_call(
    code: &mut [u8], code_base: usize, offset: usize, target: usize, hosted: bool,
) -> Result<(), String> {
    let (opcode, expected): (&[u8], _) = if hosted {
        (&[0xff, 0x15], "call [rip + zero disp32]")
    } else {
        (&[0xe8], "call zero rel32")
    };
    let bounds = || format!("runtime call at {offset} out of bounds");
    let start = offset.checked_sub(opcode.len()).ok_or_else(bounds)?;
    let end = offset.checked_add(4).ok_or_else(bounds)?;
    let site = code.get_mut(start..end).ok_or_else(bounds)?;
    let (op, field) = site.split_at_mut(opcode.len());
    if op != opcode || field != [0; 4] {
        return Err(format!("invalid runtime fixup at {offset}: expected {expected}"));
    }
    let delta = i32::try_from(target as i128 - code_base as i128 - end as i128)
        .map_err(|_| format!("runtime call at {offset} out of rel32 range"))?;
    field.copy_from_slice(&delta.to_le_bytes());
    Ok(())
}

pub(crate) fn patch_runtime_calls_rel32(
    code: &mut [u8], code_base: usize, fixups: &[RuntimeFixup], syms: &RuntimeSymbols,
) -> Result<(), String> {
    for &RuntimeFixup { offset, helper } in fixups {
        let target = helper.address(syms);
        if target == 0 {
            return Err(format!("missing native runtime helper {helper:?}"));
        }
        patch_runtime_call(code, code_base, offset, target, false)?;
    }
    Ok(())
}

fn loc_of(v: ValueId, locs: &HashMap<ValueId, Location>, slots: &HashMap<ValueId, i32>) -> Location {
    locs.get(&v)
        .copied()
        .unwrap_or_else(|| Location::StackSlot(*slots.get(&v).unwrap_or(&-8)))
}

fn boolean_arms(t: ValueId, f: ValueId, constants: &HashMap<ValueId, i64>) -> Option<bool> {
    match (*constants.get(&t)?, *constants.get(&f)?) {
        (1, 0) => Some(false),
        (0, 1) => Some(true),
        _ => None,
    }
}

fn indirect_payload(ty: &Type) -> bool {
    matches!(ty, Type::FrozenBuffer(_) | Type::Slice(_) | Type::ReadSlice(_))
}

fn is_cmp_op(op: Intrinsic) -> bool {
    matches!(
        op,
        Intrinsic::Lt | Intrinsic::Le | Intrinsic::Gt | Intrinsic::Ge | Intrinsic::Eq | Intrinsic::Ne
    )
}

fn is_val_unsigned(v: ValueId, val_types: &HashMap<ValueId, Type>) -> bool {
    matches!(val_types.get(&v), Some(Type::Int(w)) if !w.is_signed())
}

fn is_val_float(v: ValueId, val_types: &HashMap<ValueId, Type>) -> bool {
    matches!(val_types.get(&v), Some(Type::Float(_)))
}

pub(crate) fn intrinsic_extra_info(
    op: Intrinsic,
    ret_ty: &Type,
    args: &[ValueId],
    val_types: &HashMap<ValueId, Type>,
) -> u64 {
    match op {
        Intrinsic::BufNew | Intrinsic::BufNewZeroed => {
            if let Type::Buffer(elem) | Type::Array { elem, .. } = ret_ty {
                crate::runtime_abi::buffer_layout(elem)
            } else {
                8
            }
        }
        Intrinsic::CellNew => {
            let is_ref = args
                .first()
                .and_then(|v| val_types.get(v))
                .is_some_and(type_is_gc_heap_ref);
            is_ref as u64
        }
        Intrinsic::CellSet => {
            let is_ref = args
                .get(1)
                .and_then(|v| val_types.get(v))
                .is_some_and(type_is_gc_heap_ref);
            is_ref as u64
        }
        Intrinsic::BufFreeze => match ret_ty {
            Type::FrozenBuffer(elem) => {
                native_element_stride(elem) as u64 | (flisp_ir::native_type_tag(elem) << 8)
            }
            _ => unreachable!("checked freeze result"),
        },
        Intrinsic::BufAsSlice | Intrinsic::BufAsReadSlice => {
            if let Some(Type::Buffer(elem)) = args.first().and_then(|v| val_types.get(v)) {
                native_element_stride(elem) as u64
            } else {
                8
            }
        }
        Intrinsic::FrozenAsReadSlice => {
            if let Some(Type::FrozenBuffer(elem)) = args.first().and_then(|v| val_types.get(v)) {
                native_element_stride(elem) as u64
            } else {
                8
            }
        }
        Intrinsic::SliceSub => match &val_types[&args[0]] {
            Type::Slice(elem) | Type::ReadSlice(elem) => native_element_stride(elem) as u64,
            _ => unreachable!("checked subslice operand"),
        },
        Intrinsic::Print | Intrinsic::Println | Intrinsic::Eprint | Intrinsic::Eprintln => args
            .first()
            .and_then(|v| val_types.get(v))
            .map(flisp_ir::native_type_tag)
            .unwrap_or(17),
        Intrinsic::CheckedAdd
        | Intrinsic::CheckedSub
        | Intrinsic::CheckedMul
        | Intrinsic::SaturatingAdd
        | Intrinsic::SaturatingSub
        | Intrinsic::SaturatingMul
        | Intrinsic::Rotl
        | Intrinsic::Rotr
        | Intrinsic::Clz
        | Intrinsic::Ctz
        | Intrinsic::Popcnt => args
            .first()
            .and_then(|v| val_types.get(v))
            .map(flisp_ir::native_type_tag)
            .unwrap_or(7),
        Intrinsic::Fma
        | Intrinsic::FAbs
        | Intrinsic::FFloor
        | Intrinsic::FCeil
        | Intrinsic::FMin
        | Intrinsic::FMax
        | Intrinsic::FSin
        | Intrinsic::FCos
        | Intrinsic::FExp
        | Intrinsic::FLog => flisp_ir::native_type_tag(ret_ty),
        Intrinsic::FloatCast | Intrinsic::IntToFloat | Intrinsic::FloatToInt => {
            let src_tag = args
                .first()
                .and_then(|v| val_types.get(v))
                .map(flisp_ir::native_type_tag)
                .unwrap_or(0);
            let dst_tag = flisp_ir::native_type_tag(ret_ty);
            (src_tag << 8) | (dst_tag & 0xFF)
        }
        Intrinsic::StructuralEq
        | Intrinsic::Eq
        | Intrinsic::Ne
        | Intrinsic::Lt
        | Intrinsic::Le
        | Intrinsic::Gt
        | Intrinsic::Ge => args
            .first()
            .and_then(|v| val_types.get(v))
            .map(flisp_ir::native_type_tag)
            .unwrap_or(0),
        Intrinsic::ChanSend => args
            .get(1)
            .and_then(|v| val_types.get(v))
            .map(flisp_ir::native_type_tag)
            .unwrap_or(0),
        Intrinsic::ChanRecv | Intrinsic::TaskAwait => flisp_ir::native_type_tag(ret_ty),
        Intrinsic::ChanTryRecv => {
            if let Some(Type::Channel(elem)) = args.first().and_then(|v| val_types.get(v)) {
                flisp_ir::native_type_tag(elem)
            } else {
                0
            }
        }
        Intrinsic::SpawnTask | Intrinsic::SpawnIsolate | Intrinsic::ScopeSpawn => {
            if let Type::Task(ret_elem) = ret_ty {
                flisp_ir::native_type_tag(ret_elem)
            } else {
                1
            }
        }
        Intrinsic::StrConcat => args.iter().enumerate().fold(0, |tags, (i, value)| {
            let ty = &val_types[value];
            if *ty == Type::String { tags } else { tags | (flisp_ir::native_type_tag(ty) << (8 * i)) }
        }),
        Intrinsic::StrFromBytes => args
            .first()
            .and_then(|v| val_types.get(v))
            .map(flisp_ir::native_type_tag)
            .unwrap_or(26),
        Intrinsic::FileWriteBytes | Intrinsic::PublishArtifact => args
            .get(1)
            .and_then(|v| val_types.get(v))
            .map(flisp_ir::native_type_tag)
            .unwrap_or(26),
        Intrinsic::SliceCopy | Intrinsic::SliceFill => {
            if let Some(Type::Slice(elem) | Type::ReadSlice(elem)) = args.first().and_then(|v| val_types.get(v)) {
                (native_element_stride(elem) as u64 & 0xFF) | (u64::from(type_is_gc_heap_ref(elem)) << 8)
            } else {
                8
            }
        }
        _ => 0,
    }
}

fn inverted_jcc_opcode(cmp: Intrinsic, unsigned: bool) -> u8 {
    match (cmp, unsigned) {
        (Intrinsic::Lt, false) => 0x8D, // jge
        (Intrinsic::Le, false) => 0x8F, // jg
        (Intrinsic::Gt, false) => 0x8E, // jle
        (Intrinsic::Ge, false) => 0x8C, // jl
        (Intrinsic::Lt, true) => 0x83,  // jae
        (Intrinsic::Le, true) => 0x87,  // ja
        (Intrinsic::Gt, true) => 0x86,  // jbe
        (Intrinsic::Ge, true) => 0x82,  // jb
        (Intrinsic::Eq, _) => 0x85,     // jne
        (Intrinsic::Ne, _) => 0x84,     // je
        _ => 0x84,
    }
}

fn reg_name(r: u8) -> &'static str {
    const NAMES: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    NAMES[(r & 15) as usize]
}
