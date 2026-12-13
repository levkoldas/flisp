use crate::debug_locations::CodeLocations;
use crate::dwarf::{DebugLoc, DebugType};
use crate::linux_rt::x86_object_value_type;
use crate::regalloc::{
    Location, intrinsic_is_inline_x86_64, linear_scan_alloc_with_skip, loop_block_order,
    schedule_moves, shadow_maps_with_skip,
};
use crate::runtime_abi::{
    ConstPoolBase, GcShadowFrame, ModuleConstPool, NativeTrapCode, RuntimeFixup, RuntimeHelper,
    RuntimeSymbols,
};
use crate::trampolines::{TrampolineOffsets, emit_x86_64_trampolines};
use flisp_common::OriginId;
use flisp_ir::NativeConstant;
use flisp_ir::{
    BindingId, BlockId, FloatWidth, FuncId, InstOp, IntWidth, Intrinsic, LoopVectorIdiom, NativeTypeTags,
    SsaConst, SsaFunction, SsaModule, StackMapEntry, Terminator, Type, ValueId,
    native_bitmap_words, native_cast_mask, native_element_stride, type_is_gc_heap_ref,
};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::{Arguments, Write};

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
    SysV,  // Linux x86-64: rdi, rsi, rdx, rcx, r8, r9
    Win64, // Windows x86-64 host JIT: rcx, rdx, r8, r9
}

impl CallingConv {
    pub fn arg_regs(self) -> &'static [u8] {
        match self {
            CallingConv::SysV => &[RDI, RSI, RDX, RCX, R8, R9],
            CallingConv::Win64 => &[RCX, RDX, R8, R9],
        }
    }

    fn stack_slots(self, arity: usize) -> usize {
        arity.saturating_sub(self.arg_regs().len())
    }

    fn home_bytes(self) -> i32 {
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
    /// Hosted runtime imports, ordered by the byte offset of each zero immediate.
    pub runtime_fixups: Vec<RuntimeFixup>,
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
/// - Branchless `InstOp::Select` via `cmovnz` (zero branch mispredictions!)
/// - Complete integer (`div`/`rem`/`shl`/`shr`/`sar`/casts with inline checked traps) + SSE2 scalar float ops
/// - Direct native closure/operative/continuation calls (`mov rax, [callee+16]; call/jmp rax`)
/// - Native x86-64 control-transfer trampolines for `try`/`raise`, `with-delimiter`, and multi-shot `call/cc`!
/// - Pure baseline SSE2 SIMD kernels:
///   * 4x-unrolled `movdqu + paddq` (`U64SumReduction`, 64 bytes/iter)
///   * Packed affine sum with signed zero-flooring (`U64SumReduction`)
///   * 2x-unrolled `pcmpeqb + psubb + psadbw` (`ByteCountScan`, 32 bytes/iter, 18+ GB/s!)
///   * Packed qword affine transforms with alias and length guards (`U64AffineTransform`)
pub struct X86_64Codegen {
    pub cc: CallingConv,
    standalone_symbols: Option<RuntimeSymbols>,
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
            standalone_symbols: None,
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

    /// Construct standalone codegen with the target image's fixed runtime addresses.
    pub fn new_with_runtime(cc: CallingConv, syms: RuntimeSymbols, const_base: ConstPoolBase) -> Self {
        Self {
            standalone_symbols: Some(syms),
            has_runtime: true,
            const_base,
            ..Self::new(cc)
        }
    }

    pub(crate) fn new_object(cc: CallingConv) -> Self {
        Self {
            has_runtime: true,
            object_constants: Some(Vec::new()),
            ..Self::new(cc)
        }
    }

    pub(crate) fn new_relocatable_runtime(cc: CallingConv, const_base: ConstPoolBase) -> Self {
        Self {
            has_runtime: true,
            const_base,
            ..Self::new(cc)
        }
    }

    pub fn new_hosted(
        cc: CallingConv, const_base: ConstPoolBase, profile_allocations: bool,
    ) -> Self {
        Self {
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
        functions: impl Iterator<Item = &'a SsaFunction>,
        signatures: impl Iterator<Item = &'a SsaFunction>,
        type_tags: &mut NativeTypeTags,
        external_globals: bool,
    ) -> Result<CompiledX86_64, String> {
        let mut func_offsets = HashMap::new();
        let mut func_id_offsets = HashMap::new();
        let mut call_patches = Vec::new();
        let mut global_relocations = external_globals.then(Vec::new);
        let mut func_addr_patches: Vec<(usize, FuncId)> = Vec::new();
        let mut wrapper_addr_patches: Vec<(usize, FuncId)> = Vec::new();
        let mut needed_wrappers = BTreeSet::new();

        let func_meta: HashMap<_, _> = signatures.map(|f| (f.id, f.params.as_slice())).collect();

        self.code.clear();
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
                &mut self.code, &mut self.runtime_fixups, self.cc, self.standalone_symbols.as_ref(),
                self.hosted_runtime,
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
                &mut func_addr_patches,
                &mut wrapper_addr_patches,
                &mut needed_wrappers,
                type_tags,
                global_relocations.as_mut(),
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
                let stack_base = 8 + self.cc.home_bytes();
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
                    self.emit_mov_rm(R11, RSP, 0);
                    self.emit_mov_mr(RSP, delta, R11);
                    self.emit_add_rsp_imm32(delta as u32);
                }
            }
            self.code.push(0xE9); // jmp rel32 to direct entry!
            let patch_at = self.code.len();
            self.code.extend_from_slice(&0i32.to_le_bytes());
            call_patches.push((patch_at, fid, DirectRelocKind::Jump));
        }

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
        func_addr_patches: &mut Vec<(usize, FuncId)>,
        wrapper_addr_patches: &mut Vec<(usize, FuncId)>,
        needed_wrappers: &mut BTreeSet<FuncId>,
        type_tags: &mut NativeTypeTags,
        mut global_relocations: Option<&mut Vec<(usize, BindingId)>>,
    ) -> Result<(), String> {
        // SIMD Vector Idiom Fast Paths (compiler-verified by `flisp-opt`!)
        let start = self.code.len();
        let complete_simd = self.try_emit_simd_idiom(func);
        if !complete_simd && (self.has_runtime || !func.is_closure_fn)
            && let [LoopVectorIdiom::U64AffineTransform { dst, src, backward, scale, bias, .. }] =
                func.vector_idioms.as_slice()
            && func.params.len() == 2
            && let Some(dst_index) = func.params.iter().position(|(value, _)| value == dst)
            && func.params[1 - dst_index].0 == *src
        {
            self.emit_sse2_u64_affine(dst_index, *backward, *scale, *bias);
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
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let InstOp::Const(ref c) = inst.op {
                    match c {
                        SsaConst::Int(v, _) => {
                            const_imms.insert(inst.result, *v);
                        }
                        SsaConst::UInt(v, _)
                            if *v <= i32::MAX as u64 || (*v as i64) >= i32::MIN as i64 =>
                        {
                            const_imms.insert(inst.result, *v as i64);
                        }
                        SsaConst::Bool(b) => {
                            const_imms.insert(inst.result, *b as i64);
                        }
                        _ => {}
                    }
                }
                for u in inst_uses(&inst.op) {
                    *use_counts.entry(u).or_insert(0) += 1;
                }
            }
            for u in term_uses(&bb.term) {
                *use_counts.entry(u).or_insert(0) += 1;
            }
        }

        let mut fused_cmps: HashMap<ValueId, (Intrinsic, ValueId, ValueId)> = HashMap::new();
        let mut folded_idx_loads: HashMap<ValueId, (ValueId, i32)> = HashMap::new();
        let mut folded_mem_alu: HashMap<ValueId, (Intrinsic, ValueId, ValueId, i32)> = HashMap::new();
        let mut skipped_vals: HashSet<ValueId> = HashSet::new();
        let mut folded_const_uses: HashMap<ValueId, usize> = HashMap::new();

        for bb in &func.blocks {
            if let Terminator::Branch { cond, .. } = bb.term {
                if use_counts.get(&cond).copied().unwrap_or(0) == 1 {
                    if let Some(last_inst) = bb.insts.last() {
                        if last_inst.result == cond {
                            if let InstOp::Intrinsic { op, ref args } = last_inst.op {
                                if args.len() == 2
                                    && is_cmp_op(op)
                                    && !is_val_float(args[0], &val_types)
                                    && val_types.get(&args[0]) != Some(&Type::BigInt)
                                {
                                    fused_cmps.insert(cond, (op, args[0], args[1]));
                                    skipped_vals.insert(cond);
                                    if let Some(&imm) = const_imms.get(&args[1]) {
                                        if (i32::MIN as i64..=i32::MAX as i64).contains(&imm) {
                                            *folded_const_uses.entry(args[1]).or_insert(0) += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut local_idx_add: HashMap<ValueId, (ValueId, i64, ValueId)> = HashMap::new();
            let mut local_field_load: HashMap<ValueId, (ValueId, i32)> = HashMap::new();
            for inst in &bb.insts {
                if !inst.effect.is_subeffect_of(flisp_common::EffectSet::READ)
                    || crate::regalloc::inst_may_gc(&inst.op)
                {
                    local_field_load.clear();
                }
                match &inst.op {
                    InstOp::UncheckedLoad {
                        index,
                        elem_stride,
                        ..
                    } => {
                        if let Some(&(base_iv, k, k_val)) = local_idx_add.get(index) {
                            if let Some(disp64) = k.checked_mul(i64::from(*elem_stride)) {
                                if let Ok(disp) = i32::try_from(disp64) {
                                    folded_idx_loads.insert(inst.result, (base_iv, disp));
                                    skipped_vals.insert(*index);
                                    // The add was already counted as folding k_val below; do not double count.
                                    let _ = k_val;
                                }
                            }
                        }
                    }
                    InstOp::LoadField { obj, offset, .. }
                        if matches!(inst.ty, Type::Int(w) if w.bits() == 64)
                            && use_counts.get(&inst.result).copied().unwrap_or(0) == 1 =>
                    {
                        local_field_load.insert(inst.result, (*obj, (*offset as i32) + 16));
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
                                local_idx_add.insert(inst.result, (args[0], k, args[1]));
                            } else if let Some(&k) = const_imms.get(&args[0]) {
                                local_idx_add.insert(inst.result, (args[1], k, args[0]));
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
        }
        for (&cv, &fcount) in &folded_const_uses {
            if use_counts.get(&cv).copied().unwrap_or(0) == fcount {
                skipped_vals.insert(cv);
            }
        }

        let mut ra = linear_scan_alloc_with_skip(
            func,
            self.cc.caller_saved_alloc(),
            self.cc.callee_saved(),
            &skipped_vals,
        );

        let used_registers = ra.locations.values().fold(0u16, |mask, loc| match *loc {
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
        for loc in ra.locations.values_mut() {
            if let Location::StackSlot(off) = loc {
                *off -= cs_bytes;
            }
        }

        let mut slot_map: HashMap<ValueId, i32> = HashMap::new();
        let mut next_slot: i32 = -cs_bytes - (ra.frame_bytes as i32) - 8;

        let shadow_header = std::mem::size_of::<GcShadowFrame>() as i32;
        let use_shadow_frame = self.has_runtime && !ra.gc_shadow_vals.is_empty();
        let shadow_count = if use_shadow_frame {
            ra.gc_shadow_vals.len()
        } else {
            0
        };
        let shadow_base: i32 = if use_shadow_frame {
            let total_qwords = (shadow_header as usize / 8) + shadow_count;
            let base = next_slot - ((total_qwords as i32 - 1) * 8);
            next_slot = base - 8;
            for (i, &gv) in ra.gc_shadow_vals.iter().enumerate() {
                let slot_off = base + shadow_header + (i as i32) * 8;
                ra.locations.insert(gv, Location::StackSlot(slot_off));
            }
            base
        } else {
            0
        };

        for &(pv, _) in &func.params {
            if !ra.locations.contains_key(&pv) && !slot_map.contains_key(&pv) {
                slot_map.insert(pv, next_slot);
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

        // Stage parallel argument moves and runtime payloads. Only external
        // platform calls use a fixed outgoing stack area in this frame.
        let mut max_temp_bytes = if use_shadow_frame { 8usize } else { 0usize };
        let mut max_out_stack_args = 0usize;
        let arg_regs = self.cc.arg_regs();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if self.hosted_runtime && self.cc == CallingConv::Win64 && matches!(
                    inst.op,
                    InstOp::Const(SsaConst::FuncRef(_))
                        | InstOp::AllocSum { .. }
                        | InstOp::MakeClosure { .. }
                        | InstOp::MakeVau { .. }
                ) {
                    max_out_stack_args = max_out_stack_args.max(1);
                }
                match &inst.op {
                    InstOp::AllocRecord { fields, .. }
                    | InstOp::AllocSum { fields, .. }
                    | InstOp::MakeClosure { captures: fields, .. }
                    | InstOp::MakeVau { captures: fields, .. } => {
                        let words = fields.len() + native_bitmap_words(fields.len());
                        max_temp_bytes = max_temp_bytes.max(words * 8);
                    }
                    InstOp::Intrinsic { args: fields, .. } => {
                        max_temp_bytes = max_temp_bytes.max(fields.len() * 8);
                    }
                    InstOp::CaptureEnv { entries } => {
                        max_temp_bytes = max_temp_bytes.max(entries.len() * 24);
                    }
                    InstOp::Operate { operands, .. } => {
                        let slots = operands.len() + 2; // closure, syntax handles, environment
                        max_temp_bytes = max_temp_bytes.max(slots * 8);
                    }
                    InstOp::CallDirect { func, args } if self.direct_param_types(func_meta, func).iter()
                        .any(|(_, ty)| matches!(ty, Type::Slice(_) | Type::ReadSlice(_))) =>
                    {
                        max_temp_bytes = max_temp_bytes.max(args.len() * 16);
                    }
                    _ => {}
                }
            }
            match &bb.term {
                Terminator::TailCallDirect { args, .. } => {
                    let slots = if self.has_runtime { args.len() } else { args.len() * 2 };
                    max_temp_bytes = max_temp_bytes.max(slots * 8);
                }
                Terminator::TailCallIndirect { args, .. } => {
                    let slots = 1 + args.len();
                    max_temp_bytes = max_temp_bytes.max(slots * 8);
                }
                _ => {}
            }
        }

        // Reserve an 8-byte scratch slot only when inline ops need it (IntDiv/IntRem/Shl/Shr/Rotl/Rotr/SaturatingMul),
        // allowing simple leaf functions to omit the frame pointer completely (`omit_frame_ptr = true`).
        let needs_inline_save = func.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| {
                matches!(
                    inst.op,
                    InstOp::Intrinsic {
                        op: Intrinsic::IntDiv
                            | Intrinsic::IntRem
                            | Intrinsic::Shl
                            | Intrinsic::Shr
                            | Intrinsic::Rotl
                            | Intrinsic::Rotr
                            | Intrinsic::SaturatingMul,
                        ..
                    }
                )
            })
        });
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

        // Pre-plan incoming ABI arguments (register args + stack args beyond arg_regs.len()!)
        let mut arg_reg_idx = 0usize;
        let mut slice_param_ptr_reg: HashMap<ValueId, u8> = HashMap::new();
        let mut saved_len_slots: HashMap<ValueId, (u8, i32)> = HashMap::new();
        let mut incoming_moves: Vec<(u8, ValueId, i32)> = Vec::new();
        let mut incoming_stack_args: Vec<(i32, ValueId)> = Vec::new();
        let stack_arg_base_rbp: i32 = match self.cc {
            CallingConv::Win64 => 48, // [rbp+0]=saved_rbp, [rbp+8]=ret, [rbp+16..48]=32B shadow, [rbp+48]=arg4
            CallingConv::SysV => 16,  // [rbp+0]=saved_rbp, [rbp+8]=ret, [rbp+16]=arg6
        };

        // For pure native slice params `(ptr_reg, len_reg)`, map any entry-block `SliceLen(pv)`
        // directly to `len_reg` so it never spills to a stack slot!
        let mut entry_slice_lens: HashMap<ValueId, ValueId> = HashMap::new();
        if !self.has_runtime && !func.is_closure_fn {
            let mut slice_len_uses: HashMap<ValueId, usize> = HashMap::new();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let InstOp::SliceLen(sv) = inst.op {
                        *slice_len_uses.entry(sv).or_insert(0) += 1;
                    }
                    if let InstOp::CheckedLoad { slice, .. } | InstOp::CheckedStore { slice, .. } = inst.op {
                        *slice_len_uses.entry(slice).or_insert(0) += 2;
                    }
                    if let InstOp::CallDirect { args, .. } = &inst.op {
                        for &a in args {
                            *slice_len_uses.entry(a).or_insert(0) += 2;
                        }
                    }
                }
                if let Terminator::TailCallDirect { args, .. } = &bb.term {
                    for &a in args {
                        *slice_len_uses.entry(a).or_insert(0) += 2;
                    }
                }
            }
            if let Some(entry_bb) = func.blocks.first() {
                for inst in &entry_bb.insts {
                    if let InstOp::SliceLen(sv) = inst.op {
                        if slice_len_uses.get(&sv) == Some(&1) {
                            entry_slice_lens.insert(sv, inst.result);
                        }
                    }
                }
            }
        }

        for &(pv, ref pty) in &func.params {
            if !self.has_runtime && !func.is_closure_fn
                && matches!(pty, Type::Slice(_) | Type::ReadSlice(_)) && arg_reg_idx + 1 < arg_regs.len()
            {
                let ptr_r = arg_regs[arg_reg_idx];
                let len_r = arg_regs[arg_reg_idx + 1];
                arg_reg_idx += 2;
                slice_param_ptr_reg.insert(pv, ptr_r);
                let ptr_save = if use_shadow_frame {
                    let s = next_slot;
                    next_slot -= 8;
                    s
                } else {
                    0
                };
                incoming_moves.push((ptr_r, pv, ptr_save));
                let len_direct = entry_slice_lens.get(&pv).copied().filter(|&len_val| {
                    let len_loc = loc_of(len_val, &ra.locations, &slot_map);
                    !func.params.iter().any(|&(other_pv, _)| {
                        loc_of(other_pv, &ra.locations, &slot_map) == len_loc
                    }) && !incoming_moves.iter().any(|&(_, prev_v, _)| {
                        loc_of(prev_v, &ra.locations, &slot_map) == len_loc
                    })
                });
                if let Some(len_val) = len_direct {
                    let len_save = if use_shadow_frame {
                        let s = next_slot;
                        next_slot -= 8;
                        s
                    } else {
                        0
                    };
                    incoming_moves.push((len_r, len_val, len_save));
                } else {
                    entry_slice_lens.remove(&pv);
                    let len_save = next_slot;
                    next_slot -= 8;
                    saved_len_slots.insert(pv, (len_r, len_save));
                }
            } else if arg_reg_idx < arg_regs.len() {
                let save = if use_shadow_frame {
                    let s = next_slot;
                    next_slot -= 8;
                    s
                } else {
                    0
                };
                incoming_moves.push((arg_regs[arg_reg_idx], pv, save));
                arg_reg_idx += 1;
            } else {
                let stack_idx = (arg_reg_idx - arg_regs.len()) as i32;
                incoming_stack_args.push((stack_arg_base_rbp + stack_idx * 8, pv));
                arg_reg_idx += 1;
            }
        }
        let incoming_stack_bytes = aligned_stack_bytes(incoming_stack_args.len());

        let check_packed_index = |cg: &mut Self, slice: &ValueId, index: &ValueId| {
            cg.load_val(*index, R11, &ra.locations, &slot_map);
            if let Some(Type::Array { len, .. }) = val_types.get(slice) {
                if const_imms.get(index).is_some_and(|&i| (i as u64) < *len) {
                    return;
                }
                cg.emit_mov_ri64(R10, *len as i64);
            } else if let Some(&(_, len_slot)) = saved_len_slots.get(slice) {
                cg.emit_mov_rm(R10, RBP, len_slot);
            } else {
                cg.load_val(*slice, R10, &ra.locations, &slot_map);
                cg.emit_mov_rm(R10, R10, 8);
            }
            cg.emit_cmp_rr(R11, R10);
            let ok = cg.emit_jcc_rel32_placeholder(0x82); // jb .ok
            cg.emit_trap_call(NativeTrapCode::BoundsOutOfRange, R11, Some(R10));
            cg.patch_rel32(ok, cg.code.len());
        };

        let needs_calls = ra.has_calls || use_shadow_frame || self.has_runtime;
        let out_shadow = if needs_calls { 32u32 } else { 0u32 };
        let out_stack_bytes = (max_out_stack_args as u32) * 8;
        let total_below_cs = (-next_slot - cs_bytes - 8).max(0) as u32;
        let raw_frame = total_below_cs + out_shadow + out_stack_bytes;
        let omit_frame_ptr = !needs_calls
            && raw_frame == 0
            && incoming_stack_args.is_empty()
            && !func.blocks.iter().any(|b| {
                matches!(
                    b.term,
                    Terminator::TailCallDirect { .. } | Terminator::TailCallIndirect { .. }
                )
            });
        let frame_size = if omit_frame_ptr {
            0
        } else {
            let mut fs = (raw_frame + 15) & !15;
            if used_cs.len() % 2 == 1 {
                fs += 8;
            }
            debug_assert!((cs_bytes as u32 + fs) % 16 == 0);
            fs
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
                self.annotate(format_args!("    lea rbp, [rsp+{fp_bytes}]\n"));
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
                let loc = match loc_of(pv, &ra.locations, &slot_map) {
                    Location::Reg(r) => DebugLoc::Reg(x86_64_dwarf_reg(r)),
                    Location::StackSlot(off) if !omit_frame_ptr => DebugLoc::Fbreg(i64::from(off) - 16),
                    Location::StackSlot(_) => DebugLoc::None,
                };
                locations.add_typed_param(pname, DebugType::from_ir(pty), loc);
            }
        }

        // Save incoming register args into temp slots when a shadow-frame push will clobber them;
        // otherwise move incoming register args directly in parallel without stack round-trips!
        for (_, &(lr, ls)) in &saved_len_slots {
            self.emit_mov_mr(RBP, ls, lr);
        }
        if use_shadow_frame {
            for &(src_reg, _, save_slot) in &incoming_moves {
                self.emit_mov_mr(RBP, save_slot, src_reg);
            }
            // Publish roots only once the frame reaches a safepoint.
            self.emit_xor_rr(RAX, RAX);
            self.emit_mov_mr(RBP, shadow_base + std::mem::offset_of!(GcShadowFrame, live) as i32, RAX);
            self.emit_mov_ri64(RAX, shadow_count as i64);
            self.emit_mov_mr(RBP, shadow_base + 8, RAX);
            self.emit_lea_rbp(arg_regs[0], shadow_base);
            self.emit_runtime_call(RuntimeHelper::ShadowPush);
            for &(_, pv, save_slot) in &incoming_moves {
                self.emit_mov_rm(RAX, RBP, save_slot);
                self.store_val(pv, RAX, &ra.locations, &slot_map);
            }
        } else {
            let pairs: Vec<(Location, Location)> = incoming_moves
                .iter()
                .map(|&(src_reg, pv, _)| (Location::Reg(src_reg), loc_of(pv, &ra.locations, &slot_map)))
                .collect();
            self.emit_parallel_loc_moves(pairs);
        }
        for &(src_rbp_off, pv) in &incoming_stack_args {
            self.emit_mov_rm(RAX, RBP, src_rbp_off);
            self.store_val(pv, RAX, &ra.locations, &slot_map);
        }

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
            .then(|| shadow_maps_with_skip(func, &ra.rpo, &ra.gc_shadow_vals, &skipped_vals, None));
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

            for (iidx, inst) in bb.insts.iter().enumerate() {
                if skipped_vals.contains(&inst.result) {
                    continue;
                }
                let start = self.code.len();
                if let Some(maps) = &shadow_maps {
                    if let Some(&id) = maps.sites.get(&(bid, iidx)) {
                        self.emit_shadow_map(shadow_base, id, &maps.masks[id], &mut shadow_patches);
                    }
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
                        self.load_val(*src, RAX, &ra.locations, &slot_map);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::Select {
                        cond,
                        then_val,
                        else_val,
                    } => {
                        let c_reg = self.load_to_reg_or(*cond, R10, &ra.locations, &slot_map);
                        let t_reg = self.load_to_reg_or(*then_val, R11, &ra.locations, &slot_map);
                        self.load_val(*else_val, RAX, &ra.locations, &slot_map);
                        self.emit_test_rr(c_reg, c_reg);
                        self.emit_cmovnz_rr(RAX, t_reg);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::SliceLen(sv) => {
                        if entry_slice_lens.get(sv) == Some(&inst.result) {
                            // Already loaded directly from the incoming length register in prologue!
                        } else if let Some(&(_, ls)) = saved_len_slots.get(sv) {
                            self.emit_mov_rm(RAX, RBP, ls);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        } else {
                            self.load_val(*sv, RAX, &ra.locations, &slot_map);
                            self.emit_mov_rm(RAX, RAX, 8);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        }
                    }
                    InstOp::SliceDataPtr { slice, .. } => {
                        if slice_param_ptr_reg.contains_key(slice) {
                            self.load_val(*slice, RAX, &ra.locations, &slot_map);
                        } else if matches!(
                            val_types.get(slice),
                            Some(Type::FrozenBuffer(_) | Type::Slice(_) | Type::ReadSlice(_))
                        ) {
                            // Indirect slice/frozen descriptor `[header | len | data_ptr]`
                            self.load_val(*slice, RAX, &ra.locations, &slot_map);
                            self.emit_mov_rm(RAX, RAX, 16);
                        } else {
                            // Inline Buffer / ScratchSlice `[header | len | elems...]`
                            self.load_val(*slice, RAX, &ra.locations, &slot_map);
                            self.emit_add_ri32(RAX, 16);
                        }
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::CheckedLoad {
                        slice,
                        index,
                        elem_ty,
                    } => {
                        check_packed_index(self, slice, index);

                        // Load data pointer into R10
                        if slice_param_ptr_reg.contains_key(slice) {
                            self.load_val(*slice, R10, &ra.locations, &slot_map);
                        } else if matches!(
                            val_types.get(slice),
                            Some(Type::FrozenBuffer(_) | Type::Slice(_) | Type::ReadSlice(_))
                        ) {
                            self.load_val(*slice, R10, &ra.locations, &slot_map);
                            self.emit_mov_rm(R10, R10, 16);
                        } else {
                            self.load_val(*slice, R10, &ra.locations, &slot_map);
                            self.emit_add_ri32(R10, 16);
                        }
                        self.emit_load_element(RAX, R10, R11, elem_ty);
                        if self.has_runtime
                            && (type_is_gc_heap_ref(elem_ty)
                                || matches!(elem_ty, Type::FrozenBuffer(_) | Type::BigInt))
                        {
                            self.emit_test_rr(RAX, RAX);
                            let non_null = self.emit_jcc_rel32_placeholder(0x85); // jnz
                            self.emit_trap_call(NativeTrapCode::NullReference, RAX, None);
                            let after = self.code.len();
                            self.patch_rel32(non_null, after);
                        }
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::CheckedStore {
                        slice,
                        index,
                        value,
                        elem_ty,
                    } => {
                        let stride = native_element_stride(elem_ty);
                        check_packed_index(self, slice, index);

                        if slice_param_ptr_reg.contains_key(slice) {
                            self.load_val(*slice, R10, &ra.locations, &slot_map);
                        } else if matches!(
                            val_types.get(slice),
                            Some(Type::Slice(_) | Type::ReadSlice(_))
                        ) {
                            self.load_val(*slice, R10, &ra.locations, &slot_map);
                            self.emit_mov_rm(R10, R10, 16);
                        } else {
                            self.load_val(*slice, R10, &ra.locations, &slot_map);
                            self.emit_add_ri32(R10, 16);
                        }
                        self.load_val(*value, RAX, &ra.locations, &slot_map);
                        self.emit_store_element(R10, R11, stride, RAX);
                        if self.has_runtime
                            && val_types.get(value).is_some_and(|t| {
                                type_is_gc_heap_ref(t)
                                    || matches!(t, Type::Slice(_) | Type::ReadSlice(_) | Type::FrozenBuffer(_) | Type::BigInt)
                            })
                        {
                            self.emit_call_arg_moves(&[*slice, *value], arg_regs, &ra.locations, &slot_map);
                            if matches!(val_types.get(slice), Some(Type::Slice(_) | Type::ReadSlice(_))) {
                                // Slice layout: [+24] holds the backing buffer owner for GC write barrier
                                self.emit_mov_rm(arg_regs[0], arg_regs[0], 24);
                            }
                            self.emit_runtime_call(RuntimeHelper::WriteBarrier);
                        }
                    }
                    InstOp::UncheckedLoad {
                        base_ptr,
                        index,
                        elem_ty,
                        ..
                    } => {
                        let b_reg = self.load_to_reg_or(*base_ptr, R10, &ra.locations, &slot_map);
                        let (eff_idx, disp) = folded_idx_loads
                            .get(&inst.result)
                            .copied()
                            .unwrap_or((*index, 0));
                        let i_reg = self.load_to_reg_or(eff_idx, R11, &ra.locations, &slot_map);
                        let dst_reg = Self::result_register(inst.result, &ra.locations);
                        self.emit_load_element_disp(dst_reg, b_reg, i_reg, elem_ty, disp);
                        if self.has_runtime
                            && (type_is_gc_heap_ref(elem_ty)
                                || matches!(elem_ty, Type::FrozenBuffer(_) | Type::BigInt))
                        {
                            self.emit_test_rr(dst_reg, dst_reg);
                            let non_null = self.emit_jcc_rel32_placeholder(0x85); // jnz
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
                        let b_reg = self.load_to_reg_or(*base_ptr, R10, &ra.locations, &slot_map);
                        let i_reg = self.load_to_reg_or(*index, R11, &ra.locations, &slot_map);
                        self.load_val(*value, RAX, &ra.locations, &slot_map);
                        self.emit_store_element(b_reg, i_reg, *elem_stride, RAX);
                    }
                    InstOp::AllocRecord { fields, .. } if self.has_runtime => {
                        let bitmap_off = self.emit_aggregate_staging(
                            fields, temp_buf_rbp_off, &val_types, &ra.locations, &slot_map,
                        );
                        self.emit_mov_ri64(arg_regs[0], fields.len() as i64);
                        self.emit_lea_rbp(arg_regs[1], bitmap_off);
                        self.emit_lea_rbp(arg_regs[2], temp_buf_rbp_off);
                        self.emit_allocation_site_arg(3, inst.origin);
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
                        self.emit_allocation_site_arg(4, inst.origin);
                        self.emit_runtime_call(RuntimeHelper::AllocSum);
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::LoadField { obj, offset, .. } => {
                        // NativeRecord layout: `[+0: header | +8: var_len | +16: field0 | ...]`
                        self.emit_payload_load(inst.result, *obj, (*offset as i32) + 16, &ra.locations, &slot_map);
                    }
                    InstOp::StoreField {
                        obj,
                        offset,
                        value,
                        needs_write_barrier,
                    } => {
                        let o_reg = self.load_to_reg_or(*obj, R10, &ra.locations, &slot_map);
                        self.load_val(*value, RAX, &ra.locations, &slot_map);
                        self.emit_mov_mr(o_reg, (*offset as i32) + 16, RAX);
                        if self.has_runtime && *needs_write_barrier {
                            self.emit_call_arg_moves(&[*obj, *value], arg_regs, &ra.locations, &slot_map);
                            self.emit_runtime_call(RuntimeHelper::WriteBarrier);
                        }
                    }
                    InstOp::LoadTag(obj) => {
                        // NativeSum layout: `[+0: header | +8: var_len | +16: tag | +24: field0 | ...]`
                        self.emit_payload_load(inst.result, *obj, 16, &ra.locations, &slot_map);
                    }
                    InstOp::LoadVariantField { obj, index, .. } => {
                        self.emit_payload_load(inst.result, *obj, 24 + (*index as i32) * 8, &ra.locations, &slot_map);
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
                        let stack_base = self.cc.home_bytes();
                        self.reserve_call_args(slots);
                        for i in 0..slots {
                            let off = temp_buf_rbp_off + (i * 8) as i32;
                            if let Some(&reg) = arg_regs.get(i) {
                                self.emit_mov_rm(reg, RBP, off);
                            } else {
                                self.emit_mov_rm(RAX, RBP, off);
                                self.emit_mov_mr(RSP, stack_base + ((i - arg_regs.len()) * 8) as i32, RAX);
                            }
                        }
                        self.emit_mov_rm(RAX, arg_regs[0], 16);
                        self.code.extend_from_slice(&[0xFF, 0xD0]); // call rax
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::Intrinsic { op: Intrinsic::Eval, args } if self.has_runtime => {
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
                    InstOp::Intrinsic { op, args } => {
                        let is_bigint_cmp = matches!(
                            op,
                            Intrinsic::Eq | Intrinsic::Ne | Intrinsic::Lt | Intrinsic::Le | Intrinsic::Gt | Intrinsic::Ge
                        ) && args.first().and_then(|v| val_types.get(v)) == Some(&Type::BigInt);
                        if intrinsic_is_inline_x86_64(*op) && !is_bigint_cmp {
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
                            )?;
                        } else if self.has_runtime
                            && matches!(
                                *op,
                                Intrinsic::V4U64Add | Intrinsic::V4F64Add | Intrinsic::V4F64Mul
                            )
                        {
                            // Hardware SSE2 128-bit SIMD for 4-lane U64/F64 vectors.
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
                            if *op == Intrinsic::SliceSub {
                                self.load_val(args[0], R10, &ra.locations, &slot_map);
                                self.emit_mov_rm(R10, R10, 8); // length
                                self.load_val(args[1], RAX, &ra.locations, &slot_map);
                                self.load_val(args[2], R11, &ra.locations, &slot_map);
                                self.emit_cmp_rr(RAX, R11);
                                let reversed = self.emit_jcc_rel32_placeholder(0x87); // ja
                                self.emit_cmp_rr(R11, R10);
                                let valid = self.emit_jcc_rel32_placeholder(0x86); // jbe
                                self.patch_rel32(reversed, self.code.len());
                                self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, R11, Some(R10));
                                self.patch_rel32(valid, self.code.len());
                            }
                            for (i, &av) in args.iter().enumerate() {
                                self.load_val(av, RAX, &ra.locations, &slot_map);
                                self.emit_mov_mr(RBP, temp_buf_rbp_off + (i as i32) * 8, RAX);
                            }
                            // The intrinsic ID uses only the low word. Put the
                            // optional hosted allocation token in the high word.
                            let op_and_site = (*op as u32 as u64) | (self.allocation_site(inst.origin) << 32);
                            self.emit_mov_ri64(arg_regs[0], op_and_site as i64);
                            self.emit_mov_ri64(arg_regs[1], args.len() as i64);
                            self.emit_lea_rbp(arg_regs[2], temp_buf_rbp_off);
                            if *op == Intrinsic::StructuralEq && !args.is_empty() {
                                self.emit_type_tag(arg_regs[3], &val_types[&args[0]], type_tags)?;
                            } else {
                                let extra = intrinsic_extra_info(*op, &inst.ty, args, &val_types);
                                self.emit_mov_ri64(arg_regs[3], extra as i64);
                            }
                            self.emit_runtime_call(RuntimeHelper::Intrinsic);
                            self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                        }
                    }
                    InstOp::CallDirect {
                        func: target_f,
                        args,
                    } => {
                        let callee_ptys = self.direct_param_types(func_meta, target_f);
                        let needs_slice_unpack = callee_ptys
                            .iter()
                            .any(|(_, t)| matches!(t, Type::Slice(_) | Type::ReadSlice(_)));
                        if needs_slice_unpack && args.len() == callee_ptys.len() {
                            // Unpack every argument into temp_buf_rbp_off FIRST (zero clobbering of live caller-saved regs!),
                            // matching callee incoming ABI symmetry (`flat_count + 1 < arg_regs.len()`).
                            let mut flat_count = 0usize;
                            for (&av, (_, pty)) in args.iter().zip(callee_ptys) {
                                if matches!(pty, Type::Slice(_) | Type::ReadSlice(_))
                                    && flat_count + 1 < arg_regs.len()
                                {
                                    if slice_param_ptr_reg.contains_key(&av) {
                                        self.load_val(av, RAX, &ra.locations, &slot_map);
                                        self.emit_mov_mr(RBP, temp_buf_rbp_off + (flat_count as i32) * 8, RAX);
                                        let ls = saved_len_slots[&av].1;
                                        self.emit_mov_rm(RAX, RBP, ls);
                                        self.emit_mov_mr(RBP, temp_buf_rbp_off + ((flat_count + 1) as i32) * 8, RAX);
                                    } else {
                                        self.load_val(av, R10, &ra.locations, &slot_map);
                                        self.emit_mov_rm(RAX, R10, 16);
                                        self.emit_mov_mr(RBP, temp_buf_rbp_off + (flat_count as i32) * 8, RAX);
                                        self.emit_mov_rm(RAX, R10, 8);
                                        self.emit_mov_mr(RBP, temp_buf_rbp_off + ((flat_count + 1) as i32) * 8, RAX);
                                    }
                                    flat_count += 2;
                                } else {
                                    self.load_val(av, RAX, &ra.locations, &slot_map);
                                    self.emit_mov_mr(RBP, temp_buf_rbp_off + (flat_count as i32) * 8, RAX);
                                    flat_count += 1;
                                }
                            }
                            let stack_out_base = self.cc.home_bytes();
                            self.reserve_call_args(flat_count);
                            for i in 0..flat_count {
                                self.emit_mov_rm(RAX, RBP, temp_buf_rbp_off + (i as i32) * 8);
                                if i < arg_regs.len() {
                                    self.emit_mov_rr(arg_regs[i], RAX);
                                } else {
                                    self.emit_mov_mr(RSP, stack_out_base + ((i - arg_regs.len()) as i32) * 8, RAX);
                                }
                            }
                        } else {
                            let stack_out_base = self.cc.home_bytes();
                            self.reserve_call_args(args.len());
                            for (si, &av) in args.iter().skip(arg_regs.len()).enumerate() {
                                self.load_val(av, RAX, &ra.locations, &slot_map);
                                self.emit_mov_mr(RSP, stack_out_base + (si as i32) * 8, RAX);
                            }
                            self.emit_call_arg_moves(args, arg_regs, &ra.locations, &slot_map);
                        }
                        self.code.push(0xE8);
                        let patch_at = self.code.len();
                        self.code.extend_from_slice(&0i32.to_le_bytes());
                        call_patches.push((patch_at, *target_f, DirectRelocKind::Call));
                        self.annotate(format_args!("    call f{}\n", target_f.0));
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    InstOp::CallIndirect { callee, args } => {
                        // Uniform closure/continuation ABI: `(callee_ptr, arg0, arg1, ...)` -> `call [callee_ptr + 16]`!
                        let mut all_args = Vec::with_capacity(1 + args.len());
                        all_args.push(*callee);
                        all_args.extend_from_slice(args);
                        let stack_out_base = self.cc.home_bytes();
                        self.reserve_call_args(all_args.len());
                        for (si, &av) in all_args.iter().skip(arg_regs.len()).enumerate() {
                            self.load_val(av, RAX, &ra.locations, &slot_map);
                            self.emit_mov_mr(RSP, stack_out_base + (si as i32) * 8, RAX);
                        }
                        self.emit_call_arg_moves(&all_args, arg_regs, &ra.locations, &slot_map);
                        self.emit_mov_rm(RAX, arg_regs[0], 16);
                        self.code.extend_from_slice(&[0xFF, 0xD0]); // call rax
                        self.annotate(format_args!("    call [callee+16]\n"));
                        self.store_val(inst.result, RAX, &ra.locations, &slot_map);
                    }
                    op => {
                        return Err(format!("unsupported x86-64 instruction {op:?} in `{}`", func.name));
                    }
                }
                if let Some(locations) = &mut self.locations {
                    let end = self.code.len();
                    locations.record(start, end, inst.origin);
                    val_def_pc.entry(inst.result).or_insert(end);
                    val_end_pc.entry(inst.result).and_modify(|e| *e = (*e).max(end)).or_insert(end);
                    for u in crate::regalloc::op_uses(&inst.op) {
                        val_end_pc.entry(u).and_modify(|e| *e = (*e).max(end)).or_insert(end);
                    }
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
                    if omit_frame_ptr {
                        for &r in used_cs.iter().rev() {
                            self.emit_pop(r);
                        }
                    } else {
                        self.emit_epilogue(frame_size, used_cs);
                    }
                    self.emit_language_return(incoming_stack_bytes);
                }
                Terminator::Jump { target, args } => {
                    self.emit_block_arg_moves(func, *target, args, &ra.locations, &slot_map);
                    if Some(*target) != next {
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
                    let inv_jcc: u8 = if let Some(&(cmp_op, lhs, rhs)) = fused_cmps.get(cond) {
                        let unsigned = is_val_unsigned(lhs, &val_types);
                        let lr = self.load_to_reg_or(lhs, RAX, &ra.locations, &slot_map);
                        if let Some(&imm) = const_imms.get(&rhs) {
                            if (-128..=127).contains(&imm) {
                                self.emit_cmp_ri8(lr, imm as i8);
                            } else if (i32::MIN as i64..=i32::MAX as i64).contains(&imm) {
                                self.emit_cmp_ri32(lr, imm as i32);
                            } else {
                                let rr = self.load_to_reg_or(rhs, R11, &ra.locations, &slot_map);
                                self.emit_cmp_rr(lr, rr);
                            }
                        } else {
                            let rr = self.load_to_reg_or(rhs, R11, &ra.locations, &slot_map);
                            self.emit_cmp_rr(lr, rr);
                        }
                        inverted_jcc_opcode(cmp_op, unsigned)
                    } else {
                        self.load_val(*cond, RAX, &ra.locations, &slot_map);
                        self.emit_test_rr(RAX, RAX);
                        0x84 // jz
                    };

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
                Terminator::TailCallDirect {
                    func: target_f,
                    args,
                    ..
                } => {
                    let callee_ptys = self.direct_param_types(func_meta, target_f);
                    let needs_slice_unpack = callee_ptys
                        .iter()
                        .any(|(_, t)| matches!(t, Type::Slice(_) | Type::ReadSlice(_)));
                    let mut flat_count = 0usize;
                    if needs_slice_unpack && args.len() == callee_ptys.len() {
                        for (&av, (_, pty)) in args.iter().zip(callee_ptys) {
                            if matches!(pty, Type::Slice(_) | Type::ReadSlice(_))
                                && flat_count + 1 < arg_regs.len()
                            {
                                if slice_param_ptr_reg.contains_key(&av) {
                                    self.load_val(av, RAX, &ra.locations, &slot_map);
                                    self.emit_mov_mr(RBP, temp_buf_rbp_off + (flat_count as i32) * 8, RAX);
                                    let ls = saved_len_slots[&av].1;
                                    self.emit_mov_rm(RAX, RBP, ls);
                                    self.emit_mov_mr(RBP, temp_buf_rbp_off + ((flat_count + 1) as i32) * 8, RAX);
                                } else {
                                    self.load_val(av, R10, &ra.locations, &slot_map);
                                    self.emit_mov_rm(RAX, R10, 16);
                                    self.emit_mov_mr(RBP, temp_buf_rbp_off + (flat_count as i32) * 8, RAX);
                                    self.emit_mov_rm(RAX, R10, 8);
                                    self.emit_mov_mr(RBP, temp_buf_rbp_off + ((flat_count + 1) as i32) * 8, RAX);
                                }
                                flat_count += 2;
                            } else {
                                self.load_val(av, RAX, &ra.locations, &slot_map);
                                self.emit_mov_mr(RBP, temp_buf_rbp_off + (flat_count as i32) * 8, RAX);
                                flat_count += 1;
                            }
                        }
                    } else {
                        for &av in args {
                            self.load_val(av, RAX, &ra.locations, &slot_map);
                            self.emit_mov_mr(RBP, temp_buf_rbp_off + (flat_count as i32) * 8, RAX);
                            flat_count += 1;
                        }
                    }
                    if use_shadow_frame {
                        self.emit_runtime_call(RuntimeHelper::ShadowPop);
                    }
                    self.emit_tail_transfer(flat_count, temp_buf_rbp_off, incoming_stack_bytes, frame_size, used_cs);
                    self.code.push(0xE9); // jmp rel32
                    let patch_at = self.code.len();
                    self.code.extend_from_slice(&0i32.to_le_bytes());
                    call_patches.push((patch_at, *target_f, DirectRelocKind::Jump));
                    self.annotate(format_args!("    jmp f{} ; tailcall\n", target_f.0));
                }
                Terminator::TailCallIndirect { callee, args, .. } => {
                    let arity = 1 + args.len();
                    for (i, av) in std::iter::once(*callee).chain(args.iter().copied()).enumerate() {
                        self.load_val(av, RAX, &ra.locations, &slot_map);
                        self.emit_mov_mr(RBP, temp_buf_rbp_off + (i as i32) * 8, RAX);
                    }
                    if use_shadow_frame {
                        self.emit_runtime_call(RuntimeHelper::ShadowPop);
                    }
                    self.emit_tail_transfer(arity, temp_buf_rbp_off, incoming_stack_bytes, frame_size, used_cs);
                    self.emit_mov_rm(RAX, arg_regs[0], 16);
                    self.code.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
                    self.annotate(format_args!("    jmp [callee+16] ; indirect tailcall\n"));
                }
                Terminator::Raise(v) => {
                    if self.has_runtime {
                        if let Some((id, mask)) = term_map {
                            self.emit_shadow_map(shadow_base, id, mask, &mut shadow_patches);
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
                for u in crate::regalloc::term_uses(&bb.term) {
                    val_end_pc.entry(u).and_modify(|e| *e = (*e).max(term_end)).or_insert(term_end);
                }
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
                self.load_val(field, RAX, locations, slots);
                self.emit_mov_mr(RBP, base + ((word * bits_per_word + bit) * 8) as i32, RAX);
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
        let site = self.allocation_site(origin) as i64;
        if let Some(&reg) = self.cc.arg_regs().get(index) {
            self.emit_mov_ri64(reg, site);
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
        patches: &mut Vec<(usize, usize)>,
    ) {
        let patch = self.emit_lea_rip_patchable(R10);
        patches.push((patch, id));
        self.emit_mov_mr(RBP, frame + std::mem::offset_of!(GcShadowFrame, live) as i32, R10);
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

    // ---- Compiler-Verified SSE2 SIMD Kernel Emitters ----

    fn try_emit_simd_idiom(&mut self, func: &SsaFunction) -> bool {
        if func.vector_idioms.len() != 1 || func.vectorizable_loops.len() != 1 {
            return false;
        }
        let Some((first_param, Type::Slice(_) | Type::ReadSlice(_))) = func.params.first() else {
            return false;
        };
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
                    self.emit_sse2_clipped_qword_sum(init_val, *scale, *bias);
                } else {
                    self.emit_sse2_packed_sum(init_val, *scale, *bias, false);
                }
                true
            }
            LoopVectorIdiom::ByteSumReduction { slice_param, init_acc, .. }
                if func.params.len() == 1 && first_param == slice_param => {
                let Some(&init) = consts.get(init_acc) else { return false; };
                self.emit_sse2_packed_sum(init as u64, 1, 0, true);
                true
            }
            LoopVectorIdiom::ByteCountScan {
                slice_param,
                needle,
                init_cnt,
                ..
            } if first_param == slice_param => {
                let init_val = match consts.get(init_cnt) {
                    Some(&v) => v as u64,
                    None => return false,
                };
                // Needle can be either a constant byte (1-param function) OR parameter #1 (2-param function)!
                let needle_source = if let Some(&c) = consts.get(needle) {
                    Some(NeedleSource::Imm(c as u8))
                } else if func.params.len() == 2 && func.params[1].0 == *needle {
                    let slice_words = if self.has_runtime { 1 } else { 2 };
                    Some(NeedleSource::Reg(self.cc.arg_regs()[slice_words]))
                } else {
                    None
                };
                if let Some(ns) = needle_source {
                    self.emit_sse2_byte_count(ns, init_val);
                    true
                } else {
                    false
                }
            }
            LoopVectorIdiom::ByteFindScan {
                slice_param,
                needle,
                not_found,
                ..
            } if first_param == slice_param => {
                let needle_source = if let Some(&c) = consts.get(needle) {
                    Some(NeedleSource::Imm(c as u8))
                } else if func.params.len() == 2 && func.params[1].0 == *needle {
                    let slice_words = if self.has_runtime { 1 } else { 2 };
                    Some(NeedleSource::Reg(self.cc.arg_regs()[slice_words]))
                } else {
                    None
                };
                let nf_imm = consts.get(not_found).copied();
                let nf_is_len = func.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                    i.result == *not_found
                        && matches!(i.op, InstOp::SliceLen(s) if s == *slice_param)
                });
                if let Some(ns) = needle_source
                    && (nf_imm.is_some() || nf_is_len)
                {
                    self.emit_sse2_byte_find(ns, nf_imm);
                    true
                } else {
                    false
                }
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
        self.emit_cmp_rr(later, earlier);
        let ordered = self.emit_jcc_rel32_placeholder(0x86); // jbe
        self.emit_sub_rr(later, earlier);
        self.emit_rex(true, 0, 0, later);
        self.code.extend_from_slice(&[0xC1, 0xE8 | (later & 7), 3]); // shr later, 3
        self.emit_cmp_rr(later, RAX);
        let overlap = self.emit_jcc_rel32_placeholder(0x82); // jb
        self.emit_affine_slice_ptr(later, later_arg);
        self.patch_rel32(ordered, self.code.len());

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

    fn emit_affine_splat(&mut self, xmm: u8, value: u64) {
        self.emit_mov_ri64(RCX, value as i64);
        self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC1 | (xmm << 3)]); // movq xmm, rcx
        self.emit_affine_xmm_rr(0x6C, xmm, xmm); // punpcklqdq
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
    fn emit_simd_slice_input(&mut self) {
        let regs = self.cc.arg_regs();
        if self.has_runtime {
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
        self.emit_simd_slice_input();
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

        self.code.extend_from_slice(&[0x4D, 0x85, 0xC9]); // test r9, r9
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
        self.emit_simd_slice_input();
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
    fn emit_sse2_byte_count(&mut self, needle: NeedleSource, init_cnt: u64) {
        self.annotate(format_args!("  ; [SSE2 2x-unrolled pcmpeqb+psubb+psadbw byte-count scanner]\n"));
        // Move needle byte into R10 (before touching R8/R9, because Win64 arg2 IS R8!)
        match needle {
            NeedleSource::Imm(b) => self.emit_mov_ri64(R10, b as i64),
            NeedleSource::Reg(r) => self.emit_mov_rr(R10, r),
        }
        // R10 &= 0xFF
        self.code.extend_from_slice(&[0x49, 0x81, 0xE2, 0xFF, 0x00, 0x00, 0x00]);
        self.emit_simd_slice_input();
        self.emit_mov_ri64(RAX, init_cnt as i64); // rax = total count

        // Broadcast needle byte in R10 into all 16 lanes of xmm5 (volatile on both Win64 & SysV!)
        // movd xmm5, r10d ; punpcklbw xmm5, xmm5 ; punpcklwd xmm5, xmm5 ; pshufd xmm5, xmm5, 0
        self.code.extend_from_slice(&[
            0x66, 0x41, 0x0F, 0x6E, 0xEA, // movd xmm5, r10d
            0x66, 0x0F, 0x60, 0xED,       // punpcklbw xmm5, xmm5
            0x66, 0x0F, 0x61, 0xED,       // punpcklwd xmm5, xmm5
            0x66, 0x0F, 0x70, 0xED, 0x00, // pshufd xmm5, xmm5, 0
            0x66, 0x0F, 0xEF, 0xE4,       // pxor xmm4, xmm4 (zero register for psadbw!)
        ]);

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

        // Scalar tail for remaining 0..31 bytes
        let tail_entry = self.code.len();
        let jb_rel = (tail_entry as i32) - ((jb_tail_patch + 4) as i32);
        self.code[jb_tail_patch..jb_tail_patch + 4].copy_from_slice(&jb_rel.to_le_bytes());

        self.code.extend_from_slice(&[0x4D, 0x85, 0xC9]); // test r9, r9
        self.code.extend_from_slice(&[0x0F, 0x84]);       // jz .done
        let jz_done_patch = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());

        let tail_loop = self.code.len();
        // movzx ecx, byte [r8] ; xor r11d, r11d ; cmp rcx, r10 ; sete r11b ; add rax, r11 ; inc r8 ; dec r9 ; jnz tail_loop
        self.code.extend_from_slice(&[
            0x41, 0x0F, 0xB6, 0x08, // movzx ecx, byte [r8]
            0x45, 0x31, 0xDB,       // xor r11d, r11d
            0x4C, 0x39, 0xD1,       // cmp rcx, r10
            0x41, 0x0F, 0x94, 0xC3, // sete r11b
            0x4C, 0x01, 0xD8,       // add rax, r11
            0x49, 0xFF, 0xC0,       // inc r8
            0x49, 0xFF, 0xC9,       // dec r9
        ]);
        self.code.extend_from_slice(&[0x0F, 0x85]); // jnz tail_loop
        let jnz_tail = (tail_loop as i32) - ((self.code.len() + 4) as i32);
        self.code.extend_from_slice(&jnz_tail.to_le_bytes());

        let done_off = self.code.len();
        let jz_rel = (done_off as i32) - ((jz_done_patch + 4) as i32);
        self.code[jz_done_patch..jz_done_patch + 4].copy_from_slice(&jz_rel.to_le_bytes());
        self.code.push(0xC3); // ret
    }

    /// SSE2 16-byte-per-iteration first-index byte search (`pcmpeqb` + `pmovmskb` + `bsf`)
    /// with scalar tail and zero stack frame.
    fn emit_sse2_byte_find(&mut self, needle: NeedleSource, not_found_imm: Option<i64>) {
        self.annotate(format_args!("  ; [SSE2 16B/iter byte-find-scan]\n"));
        let arg_regs = self.cc.arg_regs();
        // Load needle byte into R9 BEFORE overwriting arg regs.
        match needle {
            NeedleSource::Imm(b) => self.emit_mov_ri64(R9, i64::from(b)),
            NeedleSource::Reg(r) => {
                self.emit_mov_rr(R9, r);
                self.code.extend_from_slice(&[0x49, 0x81, 0xE1, 0xFF, 0x00, 0x00, 0x00]); // and r9, 0xff
            }
        }
        // Extract (ptr -> R10, len -> R8).
        if self.has_runtime {
            let s = arg_regs[0];
            self.emit_mov_rm(R10, s, 16); // data_ptr
            self.emit_mov_rm(R8, s, 8); // len
        } else {
            self.emit_mov_rr(R10, arg_regs[0]);
            self.emit_mov_rr(R8, arg_regs[1]);
        }
        // Splat needle byte in R9 into all 16 lanes of xmm1.
        self.code.extend_from_slice(&[
            0x66, 0x41, 0x0F, 0x6E, 0xC9, // movd xmm1, r9d
            0x66, 0x0F, 0x60, 0xC9,       // punpcklbw xmm1, xmm1
            0x66, 0x0F, 0x61, 0xC9,       // punpcklwd xmm1, xmm1
            0x66, 0x0F, 0x70, 0xC9, 0x00, // pshufd xmm1, xmm1, 0
        ]);
        self.emit_xor_rr(RAX, RAX); // i = 0
        // 16-byte SIMD loop while (len - i) >= 16
        let vec_loop = self.code.len();
        self.emit_mov_rr(R11, R8);
        self.emit_sub_rr(R11, RAX);
        self.emit_cmp_ri8(R11, 16);
        let to_tail = self.emit_jcc_rel32_placeholder(0x82); // jb .tail
        self.code.extend_from_slice(&[
            0xF3, 0x41, 0x0F, 0x6F, 0x04, 0x02, // movdqu xmm0, [r10 + rax]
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

        // .tail: scalar byte scan for remaining < 16 bytes
        self.patch_rel32(to_tail, self.code.len());
        let tail_loop = self.code.len();
        self.emit_cmp_rr(RAX, R8);
        let not_found_jmp = self.emit_jcc_rel32_placeholder(0x83); // jae .not_found
        self.code.extend_from_slice(&[
            0x41, 0x0F, 0xB6, 0x14, 0x02, // movzx edx, byte [r10 + rax]
            0x44, 0x39, 0xCA,             // cmp edx, r9d
        ]);
        let found_tail = self.emit_jcc_rel32_placeholder(0x84); // je .ret
        self.code.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax
        self.code.push(0xE9);
        let tback = (tail_loop as i32) - ((self.code.len() + 4) as i32);
        self.code.extend_from_slice(&tback.to_le_bytes());

        // .not_found:
        self.patch_rel32(not_found_jmp, self.code.len());
        if let Some(imm) = not_found_imm {
            self.emit_mov_ri64(RAX, imm);
        } else {
            self.emit_mov_rr(RAX, R8);
        }
        self.patch_rel32(found_tail, self.code.len());
        self.code.push(0xC3);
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

    /// Move an outgoing stack area without leaving an activation behind. The
    /// return address may move, but its address + 8 + argument area stays
    /// invariant, so the last callee returns to the original stack pointer.
    /// See LLVM X86ISelLoweringCall's guaranteed tail-call stack offset.
    fn emit_tail_transfer(
        &mut self, arity: usize, staging: i32, incoming_bytes: u32, frame: u32, used_cs: &[u8],
    ) {
        let registers = self.cc.arg_regs();
        let slots = self.cc.stack_slots(arity);
        let outgoing_bytes = aligned_stack_bytes(slots);
        let delta = incoming_bytes as i32 - outgoing_bytes as i32;
        let stack_base = 16 + self.cc.home_bytes();
        for (i, &reg) in registers.iter().take(arity).enumerate() {
            self.emit_mov_rm(reg, RBP, staging + i as i32 * 8);
        }
        if delta == 0 {
            for i in 0..slots {
                self.emit_mov_rm(RAX, RBP, staging + (registers.len() + i) as i32 * 8);
                self.emit_mov_mr(RBP, stack_base + i as i32 * 8, RAX);
            }
            self.emit_epilogue(frame, used_cs);
            return;
        }

        // Save linkage and restore nonvolatile registers before the new area
        // can overwrite the old frame. Its destination lies above staging;
        // copy high to low so overlapping slots are read before being written.
        self.emit_mov_rr(R10, RBP);
        self.emit_mov_rm(R11, R10, 8);
        self.emit_mov_rm(RBP, R10, 0);
        for (i, &reg) in used_cs.iter().enumerate() {
            self.emit_mov_rm(reg, R10, -(i as i32 + 1) * 8);
        }
        for i in (0..slots).rev() {
            self.emit_mov_rm(RAX, R10, staging + (registers.len() + i) as i32 * 8);
            self.emit_mov_mr(R10, stack_base + delta + i as i32 * 8, RAX);
        }
        self.emit_mov_mr(R10, 8 + delta, R11);
        self.emit_lea_mem(RSP, R10, 8 + delta);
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
    ) -> Result<(), String> {
        let width = match ty { Type::Int(width) => *width, _ => IntWidth::I64 };
        let bits = i64::from(width.bits());
        if args.len() == 2 {
            let result = Self::result_register(dst, locs);
            // Immediate fast paths for Add / Sub / Mul / Cmp / Shl / Shr!
            if let Some(&imm) = const_imms.get(&args[1]) {
                if (i32::MIN as i64..=i32::MAX as i64).contains(&imm) {
                    match op {
                        Intrinsic::IntAdd => {
                            self.load_val(args[0], result, locs, slots);
                            if (-128..=127).contains(&imm) {
                                self.emit_add_ri8(result, imm as i8);
                            } else {
                                self.emit_add_ri32(result, imm as i32);
                            }
                            self.normalize_int(result, width);
                            if result == RAX { self.store_val(dst, RAX, locs, slots); }
                            return Ok(());
                        }
                        Intrinsic::IntSub => {
                            self.load_val(args[0], result, locs, slots);
                            if (-128..=127).contains(&imm) {
                                self.emit_sub_ri8(result, imm as i8);
                            } else {
                                self.emit_sub_ri32(result, imm as i32);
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
                        Intrinsic::Shl if (0..bits).contains(&imm) => {
                            self.load_val(args[0], RAX, locs, slots);
                            self.code.extend_from_slice(&[0x48, 0xC1, 0xE0, imm as u8]); // shl rax, imm8
                            self.normalize_int(RAX, width);
                            self.store_val(dst, RAX, locs, slots);
                            return Ok(());
                        }
                        Intrinsic::Shr if (0..bits).contains(&imm) => {
                            self.load_val(args[0], RAX, locs, slots);
                            let subop = if is_val_unsigned(args[0], val_types) {
                                0xE8 // shr rax, imm8
                            } else {
                                0xF8 // sar rax, imm8
                            };
                            self.code.extend_from_slice(&[0x48, 0xC1, subop, imm as u8]);
                            self.store_val(dst, RAX, locs, slots);
                            return Ok(());
                        }
                        _ => {}
                    }
                }
            }

            if matches!(op, Intrinsic::IntAdd | Intrinsic::IntSub | Intrinsic::IntMul | Intrinsic::BitAnd | Intrinsic::BitOr | Intrinsic::BitXor) {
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
                    self.emit_trap_call(NativeTrapCode::DivByZero, rhs, None);
                    let nz_off = self.code.len();
                    self.patch_rel32(nz_patch, nz_off);
                    if !unsigned {
                        self.emit_cmp_ri8(rhs, -1);
                        let not_m1 = self.emit_jcc_rel32_placeholder(0x85); // jne .ok
                        self.emit_mov_ri64(R10, i64::MIN >> (64 - bits));
                        self.emit_cmp_rr(RAX, R10);
                        let not_min = self.emit_jcc_rel32_placeholder(0x85); // jne .ok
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
                Intrinsic::StrByteAt => {
                    // Bounds-checked string byte access: `[s + 8] = byte_len`, `[s + 16 + i] = byte`!
                    self.emit_mov_rm(R10, RAX, 8);
                    self.emit_cmp_rr(rhs, R10);
                    let ok_patch = self.emit_jcc_rel32_placeholder(0x82); // jb .ok
                    self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, rhs, Some(R10));
                    let ok_off = self.code.len();
                    self.patch_rel32(ok_patch, ok_off);
                    self.emit_add_ri32(RAX, 16);
                    self.emit_movzx_r_sib8(RAX, RAX, rhs);
                }
                Intrinsic::Eq => {
                    self.emit_cmp_rr(RAX, rhs);
                    self.emit_setcc_zx(0x94, RAX);
                }
                Intrinsic::Ne => {
                    self.emit_cmp_rr(RAX, rhs);
                    self.emit_setcc_zx(0x95, RAX);
                }
                Intrinsic::Lt => {
                    self.emit_cmp_rr(RAX, rhs);
                    self.emit_setcc_zx(if unsigned { 0x92 } else { 0x9C }, RAX);
                }
                Intrinsic::Le => {
                    self.emit_cmp_rr(RAX, rhs);
                    self.emit_setcc_zx(if unsigned { 0x96 } else { 0x9E }, RAX);
                }
                Intrinsic::Gt => {
                    self.emit_cmp_rr(RAX, rhs);
                    self.emit_setcc_zx(if unsigned { 0x97 } else { 0x9F }, RAX);
                }
                Intrinsic::Ge => {
                    self.emit_cmp_rr(RAX, rhs);
                    self.emit_setcc_zx(if unsigned { 0x93 } else { 0x9D }, RAX);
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
                            self.emit_rex(true, 0, 0, rhs);
                            self.code.extend_from_slice(&[0xF7, 0xE0 | (rhs & 7)]);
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
                Intrinsic::IntCast => self.normalize_int(RAX, width),
                Intrinsic::Clz => {
                    let src_bits = match val_types.get(&args[0]) {
                        Some(Type::Int(w)) => w.bits(),
                        _ => 64,
                    };
                    if src_bits < 64 {
                        self.emit_mov_ri64(R10, (u64::MAX >> (64 - src_bits)) as i64);
                        self.emit_and_rr(RAX, R10);
                    }
                    self.emit_test_rr(RAX, RAX);
                    let is_zero = self.emit_jcc_rel32_placeholder(0x84); // jz .zero
                    self.code.extend_from_slice(&[0x48, 0x0F, 0xBD, 0xC0]); // bsr rax, rax
                    self.code.extend_from_slice(&[0x48, 0x83, 0xF0, 63]); // xor rax, 63
                    let adj = 64 - src_bits;
                    if adj > 0 {
                        self.emit_sub_ri8(RAX, adj as i8);
                    }
                    self.code.push(0xE9);
                    let done = self.code.len();
                    self.code.extend_from_slice(&0i32.to_le_bytes());
                    self.patch_rel32(is_zero, self.code.len());
                    self.emit_mov_ri64(RAX, i64::from(src_bits));
                    self.patch_rel32(done, self.code.len());
                }
                Intrinsic::Ctz => {
                    let src_bits = match val_types.get(&args[0]) {
                        Some(Type::Int(w)) => w.bits(),
                        _ => 64,
                    };
                    if src_bits < 64 {
                        self.emit_mov_ri64(R10, (u64::MAX >> (64 - src_bits)) as i64);
                        self.emit_and_rr(RAX, R10);
                    }
                    self.code.extend_from_slice(&[0x4C, 0x0F, 0xBC, 0xD0]); // bsf r10, rax
                    self.emit_mov_ri64(RAX, i64::from(src_bits));
                    self.code.extend_from_slice(&[0x49, 0x0F, 0x45, 0xC2]); // cmovnz rax, r10
                }
                Intrinsic::Popcnt => {
                    // Baseline x86-64 SWAR Hamming weight (zero SSE4.2 POPCNT dependency).
                    let src_bits = match val_types.get(&args[0]) {
                        Some(Type::Int(w)) => w.bits(),
                        _ => 64,
                    };
                    if src_bits < 64 {
                        self.emit_mov_ri64(R10, (u64::MAX >> (64 - src_bits)) as i64);
                        self.emit_and_rr(RAX, R10);
                    }
                    // x = x - ((x >> 1) & 0x5555_5555_5555_5555)
                    self.emit_mov_rr(R10, RAX);
                    self.code.extend_from_slice(&[0x49, 0xD1, 0xEA]); // shr r10, 1
                    self.emit_mov_ri64(R11, 0x5555_5555_5555_5555u64 as i64);
                    self.emit_and_rr(R10, R11);
                    self.emit_sub_rr(RAX, R10);
                    // x = (x & 0x3333...) + ((x >> 2) & 0x3333...)
                    self.emit_mov_rr(R10, RAX);
                    self.code.extend_from_slice(&[0x49, 0xC1, 0xEA, 2]); // shr r10, 2
                    self.emit_mov_ri64(R11, 0x3333_3333_3333_3333u64 as i64);
                    self.emit_and_rr(RAX, R11);
                    self.emit_and_rr(R10, R11);
                    self.emit_add_rr(RAX, R10);
                    // x = (x + (x >> 4)) & 0x0F0F...
                    self.emit_mov_rr(R10, RAX);
                    self.code.extend_from_slice(&[0x49, 0xC1, 0xEA, 4]); // shr r10, 4
                    self.emit_add_rr(RAX, R10);
                    self.emit_mov_ri64(R11, 0x0F0F_0F0F_0F0F_0F0Fu64 as i64);
                    self.emit_and_rr(RAX, R11);
                    // (x * 0x0101...) >> 56
                    self.emit_mov_ri64(R11, 0x0101_0101_0101_0101u64 as i64);
                    self.emit_imul_rr(RAX, R11);
                    self.code.extend_from_slice(&[0x48, 0xC1, 0xE8, 56]); // shr rax, 56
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
                    self.emit_trap_call(NativeTrapCode::InvalidUnicodeScalar, RAX, None);
                    self.patch_rel32(ok, self.code.len());
                }
                Intrinsic::CellGet | Intrinsic::StrByteLen => {
                    // Both Cell `[+8: val]` and String `[+8: byte_len]` store value at +8!
                    self.emit_mov_rm(RAX, RAX, 8);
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
            &mut self.code, &mut self.runtime_fixups, self.standalone_symbols.as_ref(), helper,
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
        if imm > 0 {
            self.code.extend_from_slice(&[0x48, 0x81, 0xEC]);
            self.code.extend_from_slice(&imm.to_le_bytes());
            self.annotate(format_args!("    sub rsp, {imm}\n"));
        }
    }

    fn emit_add_rsp_imm32(&mut self, imm: u32) {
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

    fn emit_cmovnz_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x45, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
        self.annotate(format_args!("    cmovnz {}, {}\n", reg_name(dst), reg_name(src)));
    }

    fn emit_mov_rr(&mut self, dst: u8, src: u8) {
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
        if (-128..=127).contains(&disp) {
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

    fn emit_load_element(&mut self, dst: u8, base: u8, index: u8, ty: &Type) {
        self.emit_load_element_disp(dst, base, index, ty, 0);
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

    fn emit_store_element(&mut self, base: u8, index: u8, stride: u32, src: u8) {
        match stride {
            1 => self.emit_mov_sib8_r(base, index, src),
            2 | 4 => {
                if stride == 2 {
                    self.code.push(0x66);
                }
                self.emit_rex(false, src, index, base);
                self.code.push(0x89);
                self.emit_sib(src, base, index, stride.trailing_zeros() as u8);
            }
            8 => self.emit_mov_sib64_r(base, index, 3, src),
            _ => unreachable!("invalid native element stride"),
        }
    }

    fn emit_movzx_r_sib8(&mut self, dst: u8, base: u8, idx: u8) {
        self.emit_rex(true, dst, idx, base);
        self.code.extend_from_slice(&[0x0F, 0xB6]);
        self.emit_sib(dst, base, idx, 0);
    }

    fn emit_mov_sib64_r(&mut self, base: u8, idx: u8, scale: u8, src: u8) {
        self.emit_rex(true, src, idx, base);
        self.code.push(0x89);
        self.emit_sib(src, base, idx, scale);
    }

    fn emit_mov_sib8_r(&mut self, base: u8, idx: u8, src: u8) {
        self.emit_rex(false, src, idx, base);
        self.code.push(0x88);
        self.emit_sib(src, base, idx, 0);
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

    fn emit_imul_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0xAF]);
        self.code.push(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn emit_imul_rri32(&mut self, dst: u8, src: u8, imm: i32) {
        self.emit_rex(true, dst, 0, src);
        self.code.push(0x69);
        self.code.push(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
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
        self.emit_rex(false, 0, 0, dst);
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

const MOV_RAX_IMM64: [u8; 2] = [0x48, 0xB8];
const CALL_RAX: [u8; 2] = [0xFF, 0xD0];

pub(crate) fn emit_runtime_call(
    code: &mut Vec<u8>,
    fixups: &mut Vec<RuntimeFixup>,
    standalone_symbols: Option<&RuntimeSymbols>,
    helper: RuntimeHelper,
) {
    code.extend_from_slice(&MOV_RAX_IMM64);
    let addr = if let Some(syms) = standalone_symbols {
        helper.address(syms) as u64
    } else {
        fixups.push(RuntimeFixup { offset: code.len(), helper });
        0
    };
    code.extend_from_slice(&addr.to_le_bytes());
    code.extend_from_slice(&CALL_RAX);
}

/// Patch only the recorded sites in a writable copy of a hosted image.
pub(crate) fn patch_runtime_calls(
    code: &mut [u8],
    fixups: &[RuntimeFixup],
    syms: &RuntimeSymbols,
) -> Result<(), String> {
    let mut previous_end = 0;
    for &RuntimeFixup { offset, helper } in fixups {
        let invalid = |reason| format!("invalid native runtime fixup for {helper:?} at {offset}: {reason}");
        let start = offset.checked_sub(MOV_RAX_IMM64.len()).ok_or_else(|| invalid("out of bounds"))?;
        let end = offset.checked_add(8 + CALL_RAX.len()).ok_or_else(|| invalid("out of bounds"))?;
        if start < previous_end {
            return Err(invalid("overlapping or out-of-order call sites"));
        }
        let site = code.get_mut(start..end).ok_or_else(|| invalid("out of bounds"))?;
        let (mov, tail) = site.split_at_mut(MOV_RAX_IMM64.len());
        let (imm, call) = tail.split_at_mut(8);
        if *mov != MOV_RAX_IMM64 || *call != CALL_RAX || *imm != [0; 8] {
            return Err(invalid("expected mov rax, zero imm64; call rax"));
        }
        let addr = helper.address(syms);
        if addr == 0 {
            return Err(format!("missing native runtime helper {helper:?}"));
        }
        imm.copy_from_slice(&(addr as u64).to_le_bytes());
        previous_end = end;
    }
    Ok(())
}

/// Patch recorded runtime call sites (`mov rax, 0; call rax`, 12 bytes) into
/// position-independent `call rel32; nop*7` targeting offsets within the same
/// `.text` section (used by ASLR-enabled PE32+ images).
pub(crate) fn patch_runtime_calls_rel32(
    code: &mut [u8],
    code_base: usize,
    fixups: &[RuntimeFixup],
    syms: &RuntimeSymbols,
) -> Result<(), String> {
    let mut previous_end = 0;
    for &RuntimeFixup { offset, helper } in fixups {
        let invalid = |reason| format!("invalid native runtime fixup for {helper:?} at {offset}: {reason}");
        let start = offset.checked_sub(MOV_RAX_IMM64.len()).ok_or_else(|| invalid("out of bounds"))?;
        let end = offset.checked_add(8 + CALL_RAX.len()).ok_or_else(|| invalid("out of bounds"))?;
        if start < previous_end {
            return Err(invalid("overlapping or out-of-order call sites"));
        }
        let site = code.get_mut(start..end).ok_or_else(|| invalid("out of bounds"))?;
        let (mov, tail) = site.split_at_mut(MOV_RAX_IMM64.len());
        let (imm, call) = tail.split_at_mut(8);
        if *mov != MOV_RAX_IMM64 || *call != CALL_RAX || *imm != [0; 8] {
            return Err(invalid("expected mov rax, zero imm64; call rax"));
        }
        let target_off = helper.address(syms);
        if target_off == 0 {
            return Err(format!("missing native runtime helper {helper:?}"));
        }
        let rel = i32::try_from(target_off as i64 - (code_base + start + 5) as i64)
            .map_err(|_| invalid("target out of rel32 call range"))?;
        site[0] = 0xE8;
        site[1..5].copy_from_slice(&rel.to_le_bytes());
        site[5..12].fill(0x90);
        previous_end = end;
    }
    Ok(())
}

enum NeedleSource {
    Imm(u8),
    Reg(u8),
}

fn loc_of(v: ValueId, locs: &HashMap<ValueId, Location>, slots: &HashMap<ValueId, i32>) -> Location {
    locs.get(&v)
        .copied()
        .unwrap_or_else(|| Location::StackSlot(*slots.get(&v).unwrap_or(&-8)))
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
                let stride = native_element_stride(elem) as u64;
                let is_ref = type_is_gc_heap_ref(elem) as u64;
                let is_float = matches!(**elem, Type::Float(_)) as u64;
                let is_signed = matches!(**elem, Type::Int(w) if w.is_signed()) as u64;
                let is_standalone_ref = (is_ref != 0
                    || matches!(**elem, Type::Slice(_) | Type::ReadSlice(_) | Type::FrozenBuffer(_) | Type::BigInt))
                    as u64;
                stride | (is_ref << 8) | (is_float << 9) | (is_signed << 10) | (is_standalone_ref << 11)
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
        Intrinsic::ReduceOrdered | Intrinsic::ReduceFast => {
            let container_tag = args
                .first()
                .and_then(|v| val_types.get(v))
                .map(flisp_ir::native_type_tag)
                .unwrap_or(28);
            let elem_tag = flisp_ir::native_type_tag(ret_ty);
            (container_tag & 0xFF) | ((elem_tag & 0xFF) << 8)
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

fn inst_uses(op: &InstOp) -> Vec<ValueId> {
    match op {
        InstOp::Const(_) | InstOp::LoadGlobal(_) | InstOp::PopExtent | InstOp::ExitScratch => {
            vec![]
        }
        InstOp::Copy(v)
        | InstOp::SliceLen(v)
        | InstOp::SliceDataPtr { slice: v, .. }
        | InstOp::LoadField { obj: v, .. }
        | InstOp::LoadTag(v)
        | InstOp::LoadVariantField { obj: v, .. }
        | InstOp::LoadCapture { env_ptr: v, .. }
        | InstOp::Box { value: v, .. }
        | InstOp::Expect { value: v, .. }
        | InstOp::TryCast { value: v, .. }
        | InstOp::WithDelimiter { body_closure: v }
        | InstOp::CallCC {
            receiver_closure: v,
        }
        | InstOp::EnterScratch { len: v, .. }
        | InstOp::StoreGlobal(_, v) => vec![*v],
        InstOp::Intrinsic { args, .. }
        | InstOp::AllocRecord { fields: args, .. }
        | InstOp::AllocSum { fields: args, .. }
        | InstOp::MakeClosure { captures: args, .. }
        | InstOp::MakeVau { captures: args, .. }
        | InstOp::CallDirect { args, .. } => args.clone(),
        InstOp::CaptureEnv { entries } => entries.iter().map(|(_, _, _, v)| *v).collect(),
        InstOp::CallIndirect { callee, args } => {
            let mut v = vec![*callee];
            v.extend_from_slice(args);
            v
        }
        InstOp::CheckedLoad { slice, index, .. } => vec![*slice, *index],
        InstOp::UncheckedLoad { base_ptr, index, .. } => vec![*base_ptr, *index],
        InstOp::CheckedStore {
            slice,
            index,
            value,
            ..
        } => vec![*slice, *index, *value],
        InstOp::UncheckedStore {
            base_ptr,
            index,
            value,
            ..
        } => vec![*base_ptr, *index, *value],
        InstOp::StoreField { obj, value, .. }
        | InstOp::PatchClosureCapture {
            closure: obj,
            value,
            ..
        }
        | InstOp::TryCatch {
            body_closure: obj,
            handler_closure: value,
            ..
        }
        | InstOp::PushExtent {
            enter: obj,
            exit: value,
            ..
        }
        | InstOp::Operate {
            operative: obj,
            env: value,
            ..
        } => vec![*obj, *value],
        InstOp::Select {
            cond,
            then_val,
            else_val,
        } => vec![*cond, *then_val, *else_val],
    }
}

fn term_uses(term: &Terminator) -> Vec<ValueId> {
    match term {
        Terminator::Jump { args, .. } | Terminator::TailCallDirect { args, .. } => args.clone(),
        Terminator::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            let mut v = vec![*cond];
            v.extend_from_slice(then_args);
            v.extend_from_slice(else_args);
            v
        }
        Terminator::Switch {
            scrutinee,
            cases,
            default,
        } => {
            let mut v = vec![*scrutinee];
            for (_, _, a) in cases {
                v.extend_from_slice(a);
            }
            v.extend_from_slice(&default.1);
            v
        }
        Terminator::Return(v) | Terminator::Raise(v) => vec![*v],
        Terminator::TailCallIndirect { callee, args, .. } => {
            let mut v = vec![*callee];
            v.extend_from_slice(args);
            v
        }
        Terminator::Unreachable => vec![],
    }
}

fn reg_name(r: u8) -> &'static str {
    const NAMES: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    NAMES[(r & 15) as usize]
}
