use crate::aarch64_rt::emit_aarch64_trampolines;
use crate::debug_locations::CodeLocations;
use crate::dwarf::{DebugLoc, DebugType};
use crate::regalloc::{
    Location, loop_block_order, schedule_moves, shadow_maps_with_skip,
};
use crate::runtime_abi::{
    ConstPoolBase, GcShadowFrame, ModuleConstPool, NativeTrapCode, RuntimeHelper, RuntimeSymbols,
};
use crate::trampolines::TrampolineOffsets;
use crate::x86_64::{DirectRelocKind, intrinsic_extra_info};
use flisp_common::OriginId;
use flisp_ir::{
    BindingId, BlockId, FloatWidth, FuncId, InstOp, IntWidth, Intrinsic, LoopVectorIdiom,
    NativeConstant, NativeTypeTags, SsaConst, SsaFunction, SsaModule, StackMapEntry, Terminator,
    Type, ValueId, native_bitmap_words, native_cast_mask, native_element_stride,
    type_is_gc_heap_ref, visit_inst_operands, visit_term_operands,
};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::{Display, Write};

#[derive(Clone, Debug)]
pub struct CompiledAarch64 {
    pub code: Vec<u8>,
    pub func_offsets: HashMap<String, usize>,
    pub func_id_offsets: HashMap<FuncId, usize>,
    /// Unresolved direct branches: instruction byte offset, target, and instruction kind.
    pub direct_relocations: Vec<(usize, FuncId, DirectRelocKind)>,
    /// Unresolved scalar globals: ADRP instruction byte offset and binding.
    pub global_relocations: Vec<(usize, BindingId)>,
    pub(crate) runtime_fixups: Vec<(usize, RuntimeHelper)>,
    pub(crate) object_constants: Vec<(usize, NativeConstant)>,
    pub(crate) object_type_sites: Vec<(usize, u32)>,
    pub(crate) object_types: Vec<Type>,
    pub const_pool: ModuleConstPool,
    pub trampolines: TrampolineOffsets,
    pub stack_maps: Vec<StackMapEntry>,
    pub asm_listing: String,
    pub(crate) locations: Option<CodeLocations>,
}

const ARG_REGS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15];

#[derive(Clone, Copy)]
struct A64Frame {
    bytes: u32,
    incoming: u32,
    saved_mask: u32,
    record: bool,
}

impl A64Frame {
    fn arg_base(self) -> u32 {
        self.bytes + u32::from(self.record) * 16
    }

    fn saved_bytes(self) -> u32 {
        self.saved_mask.count_ones() * 8
    }

    fn saved_pairs(self) -> impl Iterator<Item = (u32, u8, Option<u8>)> {
        let mut regs = (19u8..=28).filter(move |&reg| self.saved_mask & (1u32 << reg) != 0);
        (0u32..).step_by(16).map_while(move |off| Some((off, regs.next()?, regs.next())))
    }

    fn debug_loc(self, loc: Location) -> DebugLoc {
        match loc {
            Location::Reg(reg) => DebugLoc::Reg(reg),
            Location::StackSlot(off) => {
                let sp_off = self.saved_bytes() + off.unsigned_abs() - 8;
                DebugLoc::Fbreg(i64::from(sp_off) - i64::from(self.arg_base()))
            }
        }
    }
}

struct A64Operands<'a> {
    slots: &'a HashMap<ValueId, Location>,
    types: &'a HashMap<ValueId, Type>,
    slice_lengths: &'a HashMap<ValueId, Location>,
    frame: A64Frame,
}

enum ArmObjectConstant {
    String(String),
    BigInt(bool, Vec<u32>),
    NamedFunction(FuncId),
    ClosureEntry(FuncId),
}

pub(crate) fn supports_scalar_type(ty: &Type) -> bool {
    matches!(ty, Type::Unit | Type::Bool | Type::Char | Type::Int(_) | Type::Float(_))
}

pub(crate) fn supports_intrinsic<'a>(
    op: Intrinsic,
    operands: impl Iterator<Item = &'a Type>,
    result: &Type,
) -> bool {
    ScalarOp::select(op, operands, result).is_some()
}

enum ScalarOp {
    IntAlu(u32, &'static str, Option<IntWidth>),
    IntDiv(IntWidth, bool),
    Shift(IntWidth, bool),
    IntCast(IntWidth, IntWidth),
    Compare(Option<FloatWidth>, u8, &'static str),
    BoolNot,
    Bits,
    FloatAlu(FloatWidth, u32, &'static str),
    FloatMinMax(FloatWidth, bool),
    FloatFma(FloatWidth),
    FloatCast(FloatWidth, FloatWidth),
    IntToFloat(IntWidth, FloatWidth),
    FloatToInt(FloatWidth, IntWidth),
    Clz(IntWidth),
    Ctz(IntWidth),
    Popcnt(IntWidth),
    SatAdd(IntWidth),
    SatSub(IntWidth),
    SatMul(IntWidth),
    Rot(IntWidth, bool),
    CharToU32,
    U32ToChar,
    HeapLen,
    CellGet,
    StrByteAt,
}

impl ScalarOp {
    fn select<'a>(
        op: Intrinsic,
        mut operands: impl Iterator<Item = &'a Type>,
        result: &Type,
    ) -> Option<Self> {
        use Intrinsic::*;
        let (a, b, c) = (operands.next()?, operands.next(), operands.next());
        if c.is_some() && operands.next().is_some() {
            return None;
        }
        match (a, b, c, result) {
            (Type::Int(w), Some(Type::Int(IntWidth::U32)), None, Type::Int(dst))
                if w == dst && matches!(op, Shl | Shr) =>
            {
                Some(Self::Shift(*w, op == Shl))
            }
            (Type::Int(w), Some(rhs), None, Type::Int(dst)) if a == rhs && w == dst => {
                let (word, name, normalize) = match op {
                    IntAdd => (0x8B00_0000, "add", Some(*w)),
                    IntSub => (0xCB00_0000, "sub", Some(*w)),
                    IntMul => (0x9B00_7C00, "mul", Some(*w)),
                    BitAnd => (0x8A00_0000, "and", None),
                    BitOr => (0xAA00_0000, "orr", None),
                    BitXor => (0xCA00_0000, "eor", None),
                    IntDiv | IntRem => return Some(Self::IntDiv(*w, op == IntRem)),
                    SaturatingAdd => return Some(Self::SatAdd(*w)),
                    SaturatingSub => return Some(Self::SatSub(*w)),
                    SaturatingMul => return Some(Self::SatMul(*w)),
                    _ => return None,
                };
                Some(Self::IntAlu(word, name, normalize))
            }
            (Type::Int(w), None, None, Type::Int(dst)) => match op {
                IntNeg if w == dst => Some(Self::IntAlu(0xCB00_0000, "neg", Some(*w))),
                BitNot if w == dst => Some(Self::IntAlu(0xAA20_0000, "mvn", Some(*w))),
                IntCast => Some(Self::IntCast(*w, *dst)),
                Clz if *dst == IntWidth::U32 => Some(Self::Clz(*w)),
                Ctz if *dst == IntWidth::U32 => Some(Self::Ctz(*w)),
                Popcnt if *dst == IntWidth::U32 => Some(Self::Popcnt(*w)),
                _ => None,
            },
            (Type::Bool, Some(Type::Bool), None, Type::Bool)
                if matches!(op, BitAnd | BitOr | BitXor) =>
            {
                let (word, name) = match op {
                    BitAnd => (0x8A00_0000, "and"),
                    BitOr => (0xAA00_0000, "orr"),
                    BitXor => (0xCA00_0000, "eor"),
                    _ => unreachable!(),
                };
                Some(Self::IntAlu(word, name, None))
            }
            (src, Some(rhs), None, Type::Bool) if src == rhs => {
                let (fp, unsigned) = match src {
                    Type::Int(w) => (None, !w.is_signed()),
                    Type::Float(w) => (Some(*w), false),
                    Type::Char => (None, true),
                    Type::Bool | Type::Symbol if matches!(op, Eq | Ne) => (None, false),
                    _ => return None,
                };
                let (cond, name) = match op {
                    Eq => (0, "eq"),
                    Ne => (1, "ne"),
                    // FCMP sets NZCV=0011 for unordered; none of MI, LS, GT or GE match it.
                    Lt if fp.is_some() => (4, "mi"),
                    Lt if unsigned => (3, "lo"),
                    Le if fp.is_some() || unsigned => (9, "ls"),
                    Gt if unsigned => (8, "hi"),
                    Ge if unsigned => (2, "hs"),
                    Lt => (11, "lt"),
                    Le => (13, "le"),
                    Gt => (12, "gt"),
                    Ge => (10, "ge"),
                    _ => return None,
                };
                Some(Self::Compare(fp, cond, name))
            }
            (Type::Bool, None, None, Type::Bool) if op == BoolNot => Some(Self::BoolNot),
            (Type::Float(w), Some(rhs), None, Type::Float(dst)) if a == rhs && w == dst => {
                let (word, name) = match op {
                    FAdd => (0x1E20_2800, "fadd"),
                    FSub => (0x1E20_3800, "fsub"),
                    FMul => (0x1E20_0800, "fmul"),
                    FDiv => (0x1E20_1800, "fdiv"),
                    FMin | FMax => return Some(Self::FloatMinMax(*w, op == FMin)),
                    _ => return None,
                };
                Some(Self::FloatAlu(*w, word, name))
            }
            (Type::Float(w), Some(rhs), Some(addend), Type::Float(dst))
                if op == Fma && a == rhs && a == addend && w == dst =>
            {
                Some(Self::FloatFma(*w))
            }
            (Type::Float(w), None, None, Type::Float(dst)) => {
                if op == FloatCast {
                    return Some(Self::FloatCast(*w, *dst));
                }
                if w != dst {
                    return None;
                }
                let (word, name) = match op {
                    FNeg => (0x1E21_4000, "fneg"),
                    FAbs => (0x1E20_C000, "fabs"),
                    FSqrt => (0x1E21_C000, "fsqrt"),
                    FFloor => (0x1E25_4000, "frintm"),
                    FCeil => (0x1E24_C000, "frintp"),
                    _ => return None,
                };
                Some(Self::FloatAlu(*w, word, name))
            }
            (Type::Int(src), None, None, Type::Float(dst)) if op == IntToFloat =>
                Some(Self::IntToFloat(*src, *dst)),
            (Type::Float(src), None, None, Type::Int(dst)) if op == FloatToInt =>
                Some(Self::FloatToInt(*src, *dst)),
            (Type::Int(IntWidth::U32), None, None, Type::Float(FloatWidth::F32))
                if op == BitcastU32ToF32 => Some(Self::Bits),
            (Type::Int(IntWidth::U64), None, None, Type::Float(FloatWidth::F64))
                if op == BitcastU64ToF64 => Some(Self::Bits),
            (Type::Float(FloatWidth::F32), None, None, Type::Int(IntWidth::U32))
                if op == BitcastF32ToU32 => Some(Self::Bits),
            (Type::Float(FloatWidth::F64), None, None, Type::Int(IntWidth::U64))
                if op == BitcastF64ToU64 => Some(Self::Bits),
            (Type::Int(w), Some(Type::Int(IntWidth::U32)), None, Type::Int(dst))
                if w == dst && matches!(op, Rotl | Rotr) =>
            {
                Some(Self::Rot(*w, op == Rotl))
            }
            (Type::Char, None, None, Type::Int(IntWidth::U32)) if op == CharToU32 => Some(Self::CharToU32),
            (Type::Int(IntWidth::U32), None, None, Type::Char) if op == U32ToChar => Some(Self::U32ToChar),
            (_, None, None, Type::Int(IntWidth::USize))
                if matches!(op, StrByteLen | BufLen | FrozenLen) =>
            {
                Some(Self::HeapLen)
            }
            (Type::Cell(_), None, None, _) if op == CellGet => Some(Self::CellGet),
            (Type::String, Some(Type::Int(IntWidth::USize)), None, Type::Int(IntWidth::U8))
                if op == StrByteAt =>
            {
                Some(Self::StrByteAt)
            }
            _ => None,
        }
    }
}

fn fp_format(width: FloatWidth) -> (u32, char, char) {
    match width {
        FloatWidth::F32 => (0, 's', 'w'),
        FloatWidth::F64 => (1 << 22, 'd', 'x'),
    }
}

impl CompiledAarch64 {
    pub fn from_runtime_parts(
        code: Vec<u8>,
        func_offsets: HashMap<String, usize>,
        runtime_fixups: Vec<(usize, RuntimeHelper)>,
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
            object_constants: Vec::new(),
            object_type_sites: Vec::new(),
            object_types: Vec::new(),
            const_pool,
            trampolines,
            stack_maps: Vec::new(),
            asm_listing: String::new(),
            locations: None,
        }
    }
}

pub struct Aarch64Codegen {
    words: Vec<u32>,
    has_runtime: bool,
    hosted_runtime: bool,
    alloc_profiling: bool,
    standalone_symbols: Option<RuntimeSymbols>,
    const_base: ConstPoolBase,
    trampolines: TrampolineOffsets,
    const_pool: ModuleConstPool,
    runtime_fixups: Vec<(usize, RuntimeHelper)>,
    object_constants: Option<Vec<(usize, ArmObjectConstant)>>,
    object_type_sites: Vec<(usize, u32)>,
    object_types: HashMap<Type, u32>,
    stack_maps: Vec<StackMapEntry>,
    listing: Option<String>,
    locations: Option<CodeLocations>,
}

impl Default for Aarch64Codegen {
    fn default() -> Self {
        Self::new()
    }
}

impl Aarch64Codegen {
    pub fn new() -> Self {
        Self {
            words: Vec::with_capacity(1024),
            has_runtime: false,
            hosted_runtime: false,
            alloc_profiling: false,
            standalone_symbols: None,
            const_base: ConstPoolBase::default(),
            trampolines: TrampolineOffsets::default(),
            const_pool: ModuleConstPool::default(),
            runtime_fixups: Vec::new(),
            object_constants: None,
            object_type_sites: Vec::new(),
            object_types: HashMap::new(),
            stack_maps: Vec::new(),
            listing: None,
            locations: None,
        }
    }

    pub fn new_with_runtime(syms: RuntimeSymbols, const_base: ConstPoolBase) -> Self {
        Self {
            has_runtime: true,
            standalone_symbols: Some(syms),
            const_base,
            ..Self::new()
        }
    }

    pub(crate) fn new_relocatable_runtime() -> Self {
        Self {
            has_runtime: true,
            ..Self::new()
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) fn new_hosted_relocatable(const_base: ConstPoolBase, alloc_profiling: bool) -> Self {
        Self {
            has_runtime: true,
            hosted_runtime: true,
            alloc_profiling,
            const_base,
            ..Self::new()
        }
    }

    pub(crate) fn new_object() -> Self {
        Self {
            has_runtime: true,
            object_constants: Some(Vec::new()),
            ..Self::new()
        }
    }

    pub(crate) fn collect_debug_locations(&mut self) {
        self.locations = Some(CodeLocations::default());
    }

    pub fn collect_assembly_listing(&mut self) {
        self.listing = Some(String::new());
    }

    pub fn compile_module(&mut self, module: &SsaModule) -> CompiledAarch64 {
        self.compile_functions(module.functions.iter(), false)
            .expect("complete AArch64 module must have valid function references")
    }

    /// Emit only `selected` with the private native calling convention.
    /// Direct branches to omitted functions and globals are left for the object linker.
    pub fn compile_subset(
        &mut self,
        module: &SsaModule,
        selected: &HashSet<FuncId>,
    ) -> Result<CompiledAarch64, String> {
        let signatures: HashMap<_, _> = module.functions.iter().map(|f| (f.id, f)).collect();
        self.emit_functions(
            module.functions.iter().filter(|f| selected.contains(&f.id)),
            true,
            Some(&signatures),
            &mut NativeTypeTags::default(),
        )
    }

    pub(crate) fn compile_functions<'a>(
        &mut self,
        functions: impl Iterator<Item = &'a SsaFunction>,
        static_executable: bool,
    ) -> Result<CompiledAarch64, String> {
        self.emit_functions(functions, static_executable, None, &mut NativeTypeTags::default())
    }

    pub(crate) fn compile_functions_managed<'a>(
        &mut self,
        functions: impl Iterator<Item = &'a SsaFunction> + Clone,
        type_tags: &mut NativeTypeTags,
    ) -> Result<CompiledAarch64, String> {
        self.emit_functions(functions, false, None, type_tags)
    }

    fn emit_functions<'a>(
        &mut self,
        functions: impl Iterator<Item = &'a SsaFunction>,
        static_executable: bool,
        signatures: Option<&HashMap<FuncId, &SsaFunction>>,
        type_tags: &mut NativeTypeTags,
    ) -> Result<CompiledAarch64, String> {
        let mut func_offsets = HashMap::new();
        let mut func_id_offsets = HashMap::new();
        let mut call_patches = Vec::new();
        let mut func_addr_patches: Vec<(usize, FuncId)> = Vec::new();
        let mut wrapper_addr_patches: Vec<(usize, FuncId)> = Vec::new();
        let mut needed_wrappers = BTreeSet::new();
        let mut func_arities: HashMap<FuncId, usize> = signatures
            .map(|s| s.iter().map(|(&id, f)| (id, f.params.len())).collect())
            .unwrap_or_default();
        let mut global_relocations = signatures.map(|_| Vec::new());

        self.words.clear();
        self.runtime_fixups.clear();
        if let Some(c) = &mut self.object_constants {
            c.clear();
        }
        self.object_type_sites.clear();
        self.object_types.clear();
        self.stack_maps.clear();
        self.const_pool = ModuleConstPool::default();
        if let Some(listing) = &mut self.listing {
            listing.clear();
        }
        if let Some(locations) = &mut self.locations {
            *locations = CodeLocations::default();
        }

        if self.has_runtime {
            self.trampolines = emit_aarch64_trampolines(
                &mut self.words,
                &mut self.runtime_fixups,
                self.standalone_symbols.as_ref(),
                self.hosted_runtime,
            );
        }

        let scalar_check = static_executable && !self.has_runtime;
        for func in functions {
            func_arities.insert(func.id, func.params.len());
            if scalar_check {
                Self::check_signature(func)?;
            }
            if self.has_runtime {
                while self.words.len() % 4 != 0 {
                    self.words.push(0xD503_201F); // align to 16 bytes
                }
            }
            let start_byte = self.words.len() * 4;
            func_offsets.insert(func.name.clone(), start_byte);
            func_id_offsets.insert(func.id, start_byte);
            if let Some(listing) = &mut self.listing {
                writeln!(listing, "\n// fn {} ({:?}) @ +0x{:x}", func.name, func.entry_conv, start_byte).unwrap();
            }
            if let Some(locations) = &mut self.locations {
                locations.begin_function(&func.name, &func.param_names, start_byte);
            }
            self.compile_function(
                func,
                &mut call_patches,
                &mut func_addr_patches,
                &mut wrapper_addr_patches,
                &mut needed_wrappers,
                type_tags,
                scalar_check,
                global_relocations.as_mut(),
            )?;
            if let Some(locations) = &mut self.locations {
                locations.end_function(self.words.len() * 4);
            }
        }

        // First-class named-function wrappers drop the closure env in x0 and tail-branch to the target.
        let mut wrapper_offsets: HashMap<FuncId, usize> = HashMap::new();
        for fid in needed_wrappers {
            while self.words.len() % 4 != 0 {
                self.words.push(0xD503_201F);
            }
            let woff = self.words.len() * 4;
            wrapper_offsets.insert(fid, woff);
            let arity = *func_arities
                .get(&fid)
                .ok_or_else(|| format!("missing signature for AArch64 function {}", fid.0))?;
            for pair in ARG_REGS.windows(2).take(arity) {
                self.emit_mov_rr(pair[0], pair[1]);
            }
            if arity >= ARG_REGS.len() {
                let stack_slots = arity - ARG_REGS.len();
                let incoming_bytes = stack_arg_bytes(arity + 1);
                let outgoing_bytes = stack_arg_bytes(arity);
                let delta = incoming_bytes - outgoing_bytes;
                self.emit_stack(true, ARG_REGS[ARG_REGS.len() - 1], 0);
                for i in 0..stack_slots as u32 {
                    let idx = if delta == 0 { i } else { stack_slots as u32 - 1 - i };
                    self.emit_stack(true, 9, (idx + 1) * 8);
                    self.emit_stack(false, 9, idx * 8 + delta);
                }
                if delta != 0 {
                    self.emit_adjust_sp(delta, true);
                }
            }
            let widx = self.words.len();
            self.emit(0x1400_0000, format_args!("b f{} // wrapper", fid.0));
            call_patches.push((widx, fid, DirectRelocKind::Jump));
        }

        // Patch BL / B inter-function calls
        let mut direct_relocations = Vec::new();
        for (widx, target_fid, kind) in call_patches {
            if let Some(signatures) = signatures {
                let target = signatures.get(&target_fid)
                    .ok_or_else(|| format!("missing signature for AArch64 function {}", target_fid.0))?;
                if scalar_check {
                    Self::check_signature(target)?;
                }
            }
            if let Some(&target_byte) = func_id_offsets.get(&target_fid) {
                let delta = (target_byte / 4) as i64 - widx as i64;
                if !(-(1 << 25)..(1 << 25)).contains(&delta) {
                    return Err(format!("AArch64 branch out of range at byte {}", widx * 4));
                }
                self.words[widx] |= (delta as u32) & 0x03FF_FFFF;
            } else if signatures.is_some() {
                direct_relocations.push((widx * 4, target_fid, kind));
            } else {
                return Err(format!("unresolved AArch64 direct branch to function {}", target_fid.0));
            }
        }
        for (widx, target_fid) in func_addr_patches {
            let &target_byte = func_id_offsets
                .get(&target_fid)
                .ok_or_else(|| format!("unresolved AArch64 address of function {}", target_fid.0))?;
            patch_adr_word(&mut self.words, widx, target_byte / 4)?;
        }
        for (widx, target_fid) in wrapper_addr_patches {
            let &target_byte = wrapper_offsets
                .get(&target_fid)
                .ok_or_else(|| format!("unresolved AArch64 wrapper of function {}", target_fid.0))?;
            patch_adr_word(&mut self.words, widx, target_byte / 4)?;
        }

        let object_constants = self
            .object_constants
            .as_mut()
            .map_or(Ok(Vec::new()), |constants| {
                constants
                    .drain(..)
                    .map(|(site, c)| {
                        let resolved = match c {
                            ArmObjectConstant::String(s) => NativeConstant::String(s),
                            ArmObjectConstant::BigInt(negative, limbs) => NativeConstant::BigInt { negative, limbs },
                            ArmObjectConstant::NamedFunction(id) => {
                                let &entry = wrapper_offsets
                                    .get(&id)
                                    .ok_or_else(|| format!("missing AArch64 wrapper {}", id.0))?;
                                NativeConstant::ClosedFunction {
                                    entry: u32::try_from(entry)
                                        .map_err(|_| "closed function entry exceeds object format")?,
                                }
                            }
                            ArmObjectConstant::ClosureEntry(id) => {
                                let &entry = func_id_offsets
                                    .get(&id)
                                    .ok_or_else(|| format!("missing AArch64 closure {}", id.0))?;
                                NativeConstant::ClosedFunction {
                                    entry: u32::try_from(entry)
                                        .map_err(|_| "closed function entry exceeds object format")?,
                                }
                            }
                        };
                        Ok::<_, String>((site, resolved))
                    })
                    .collect::<Result<Vec<_>, String>>()
            })?;
        let mut object_types = vec![Type::Unit; self.object_types.len()];
        for (ty, idx) in self.object_types.drain() {
            object_types[idx as usize] = ty;
        }

        let mut code = Vec::with_capacity(self.words.len() * 4);
        for w in self.words.drain(..) {
            code.extend_from_slice(&w.to_le_bytes());
        }
        Ok(CompiledAarch64 {
            code,
            func_offsets,
            func_id_offsets,
            direct_relocations,
            global_relocations: global_relocations.unwrap_or_default(),
            runtime_fixups: std::mem::take(&mut self.runtime_fixups),
            object_constants,
            object_type_sites: std::mem::take(&mut self.object_type_sites),
            object_types,
            const_pool: std::mem::take(&mut self.const_pool),
            trampolines: self.trampolines,
            stack_maps: std::mem::take(&mut self.stack_maps),
            asm_listing: self.listing.as_mut().map(std::mem::take).unwrap_or_default(),
            locations: self.locations.take(),
        })
    }

    fn check_signature(func: &SsaFunction) -> Result<(), String> {
        if func.params.iter().any(|(_, ty)| !supports_scalar_type(ty))
            || !supports_scalar_type(&func.ret_ty)
        {
            return Err(format!("unsupported AArch64 scalar signature for `{}`", func.name));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_function(
        &mut self,
        func: &SsaFunction,
        call_patches: &mut Vec<(usize, FuncId, DirectRelocKind)>,
        func_addr_patches: &mut Vec<(usize, FuncId)>,
        wrapper_addr_patches: &mut Vec<(usize, FuncId)>,
        needed_wrappers: &mut BTreeSet<FuncId>,
        type_tags: &mut NativeTypeTags,
        static_executable: bool,
        mut global_relocations: Option<&mut Vec<(usize, BindingId)>>,
    ) -> Result<(), String> {
        let fn_start_byte = self.words.len() * 4;
        if self.try_emit_neon_idiom(func) {
            self.record_simd(func, fn_start_byte);
            return Ok(());
        }

        // Pre-scan uses, small 12-bit immediates, fused compares, MADD, and ADD/SUB #imm12 BEFORE
        // register allocation so folded constants & fused ops never waste registers or stack slots.
        let val_types = func.val_type_map();
        let mut needs_record = false;
        let mut max_temp_bytes = 0u32;
        let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
        let mut small_consts: HashMap<ValueId, u32> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                let (calls, temp_words) = match &inst.op {
                    InstOp::CallDirect { .. } | InstOp::CallIndirect { .. } => (true, 0),
                    _ if !self.has_runtime => (false, 0),
                    InstOp::MakeClosure { captures, .. } if captures.is_empty() && self.object_constants.is_some() => (false, 0),
                    InstOp::Const(_) if self.object_constants.is_some() => (false, 0),
                    InstOp::AllocRecord { fields, .. }
                    | InstOp::AllocSum { fields, .. }
                    | InstOp::MakeClosure { captures: fields, .. }
                    | InstOp::MakeVau { captures: fields, .. } => (true, fields.len() + native_bitmap_words(fields.len())),
                    InstOp::CaptureEnv { entries } => (true, entries.len() * 3),
                    InstOp::Operate { operands, .. } => (true, operands.len() + 2),
                    InstOp::Intrinsic { op, args } => match op {
                        Intrinsic::BufAsReadSlice if matches!(val_types.get(&args[0]), Some(Type::Slice(_))) => (false, 0),
                        Intrinsic::Eval if args.len() == 2 => (true, 1),
                        Intrinsic::V4U64Add | Intrinsic::V4F64Add | Intrinsic::V4F64Mul | Intrinsic::V4F64Fma => (true, 1),
                        _ if supports_intrinsic(*op, args.iter().map(|v| &val_types[v]), &inst.ty) => (false, 0),
                        _ => (true, args.len()),
                    },
                    _ => (crate::regalloc::inst_clobbers_caller_saved(&inst.op), 0),
                };
                needs_record |= calls;
                max_temp_bytes = max_temp_bytes.max((temp_words * 8) as u32);
                if let InstOp::Const(ref c) = inst.op {
                    match c {
                        SsaConst::Int(v, w) if w.bits() == 64 && (0..4096).contains(v) => {
                            small_consts.insert(inst.result, *v as u32);
                        }
                        SsaConst::UInt(v, w) if w.bits() == 64 && *v < 4096 => {
                            small_consts.insert(inst.result, *v as u32);
                        }
                        _ => {}
                    }
                }
                visit_inst_operands(&inst.op, |u| {
                    *use_counts.entry(u).or_insert(0) += 1;
                });
            }
            needs_record |= matches!(bb.term, Terminator::Raise(_));
            visit_term_operands(&bb.term, |u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }

        let mut folded_consts: HashSet<ValueId> = HashSet::new();
        let mut fused_cmps: HashMap<ValueId, (Option<FloatWidth>, u8, &'static str, ValueId, ValueId)> = HashMap::new();
        let mut skipped_insts: HashSet<ValueId> = HashSet::new();
        let mut fused_madds: HashMap<ValueId, (ValueId, ValueId, ValueId)> = HashMap::new();
        let mut folded_imm_alu: HashMap<ValueId, (bool, ValueId, u32)> = HashMap::new();
        let mut fused_ldps: HashMap<ValueId, (ValueId, u32, ValueId)> = HashMap::new();

        for bb in &func.blocks {
            // Fused compare feeding a single Branch at block end.
            if let Terminator::Branch { cond, .. } = bb.term {
                if use_counts.get(&cond).copied().unwrap_or(0) == 1 {
                    if let Some(last_inst) = bb.insts.last() {
                        if last_inst.result == cond {
                            if let InstOp::Intrinsic { op, ref args } = last_inst.op {
                                if args.len() == 2 {
                                    if let Some(ScalarOp::Compare(fp, ccode, cname)) =
                                        ScalarOp::select(op, args.iter().map(|v| &val_types[v]), &last_inst.ty)
                                    {
                                        fused_cmps.insert(cond, (fp, ccode, cname, args[0], args[1]));
                                        skipped_insts.insert(cond);
                                        if fp.is_none()
                                            && small_consts.contains_key(&args[1])
                                            && use_counts.get(&args[1]).copied().unwrap_or(0) == 1
                                        {
                                            folded_consts.insert(args[1]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Consecutive MADD and ADD/SUB #imm12 fusions (independent of register allocation).
            let mut idx = 0usize;
            while idx < bb.insts.len() {
                let inst = &bb.insts[idx];
                if skipped_insts.contains(&inst.result) {
                    idx += 1;
                    continue;
                }
                if idx + 1 < bb.insts.len() {
                    let next = &bb.insts[idx + 1];
                    if !skipped_insts.contains(&next.result)
                        && !crate::regalloc::inst_may_gc(&inst.op)
                        && !crate::regalloc::inst_may_gc(&next.op)
                        && let (
                            InstOp::Intrinsic { op: Intrinsic::IntMul, args: margs },
                            InstOp::Intrinsic { op: Intrinsic::IntAdd, args: aargs },
                        ) = (&inst.op, &next.op)
                        && margs.len() == 2
                        && aargs.len() == 2
                        && use_counts.get(&inst.result).copied().unwrap_or(0) == 1
                        && matches!(inst.ty, Type::Int(w) if w.bits() == 64)
                        && inst.ty == next.ty
                    {
                        let acc = if aargs[0] == inst.result {
                            Some(aargs[1])
                        } else if aargs[1] == inst.result {
                            Some(aargs[0])
                        } else {
                            None
                        };
                        if let Some(acc) = acc {
                            skipped_insts.insert(inst.result);
                            fused_madds.insert(next.result, (margs[0], margs[1], acc));
                            idx += 2;
                            continue;
                        }
                    }
                }
                if let InstOp::Intrinsic { op, ref args } = inst.op {
                    if args.len() == 2 && matches!(inst.ty, Type::Int(w) if w.bits() == 64) {
                        if op == Intrinsic::IntAdd {
                            if let Some(&imm) = small_consts.get(&args[1]) {
                                if use_counts.get(&args[1]).copied().unwrap_or(0) == 1 {
                                    folded_consts.insert(args[1]);
                                    folded_imm_alu.insert(inst.result, (true, args[0], imm));
                                }
                            } else if let Some(&imm) = small_consts.get(&args[0]) {
                                if use_counts.get(&args[0]).copied().unwrap_or(0) == 1 {
                                    folded_consts.insert(args[0]);
                                    folded_imm_alu.insert(inst.result, (true, args[1], imm));
                                }
                            }
                        } else if op == Intrinsic::IntSub {
                            if let Some(&imm) = small_consts.get(&args[1]) {
                                if use_counts.get(&args[1]).copied().unwrap_or(0) == 1 {
                                    folded_consts.insert(args[1]);
                                    folded_imm_alu.insert(inst.result, (false, args[0], imm));
                                }
                            }
                        }
                    }
                }
                idx += 1;
            }
        }
        let mut pre_skip: HashSet<ValueId> = skipped_insts.clone();
        pre_skip.extend(folded_consts.iter().copied());

        let mut entry_regs = ARG_REGS;
        let mut entry_count = ARG_REGS.len();
        let mut reserved = 0u32;
        let mut param_words = func.params.len();
        let mut slice_len_loc = HashMap::new();
        let mut slice_slots = 0u32;
        if !self.has_runtime {
            param_words = 0;
            for (idx, &(pv, ref ty)) in func.params.iter().enumerate() {
                if let Some(&src) = ARG_REGS.get(param_words) {
                    entry_regs[idx] = src;
                } else {
                    entry_count = entry_count.min(idx);
                }
                param_words += 1;
                if matches!(ty, Type::Slice(_) | Type::ReadSlice(_)) {
                    if use_counts.contains_key(&pv) {
                        if !needs_record && let Some(&reg) = ARG_REGS.get(param_words) {
                            slice_len_loc.insert(pv, Location::Reg(reg));
                            reserved |= 1 << reg;
                        } else {
                            slice_slots += 1;
                        }
                    }
                    param_words += 1;
                }
            }
        }
        let mut caller_regs = ARG_REGS;
        let mut reg_count = ARG_REGS.len();
        if reserved != 0 {
            reg_count = 0;
            for reg in ARG_REGS {
                if reserved & (1 << reg) == 0 {
                    caller_regs[reg_count] = reg;
                    reg_count += 1;
                }
            }
        }
        let aarch64_inline = |op: Intrinsic, args: &[ValueId], res_ty: &Type, vt: &HashMap<ValueId, Type>| {
            supports_intrinsic(op, args.iter().map(|v| &vt[v]), res_ty)
        };
        let ra = crate::regalloc::linear_scan_alloc_with_predicate(
            func,
            &caller_regs[..reg_count],
            &[19, 20, 21, 22, 23, 24, 25, 26, 27, 28],
            &pre_skip,
            Some(&aarch64_inline),
            self.has_runtime,
            self.hosted_runtime,
            &entry_regs[..entry_count],
            Some(0),
        );
        let use_shadow_frame = self.has_runtime && !ra.gc_shadow_vals.is_empty();
        let mut slots = ra.locations;
        let volatile = |v: &ValueId| matches!(slots.get(v), Some(Location::Reg(0..=15)));
        if use_shadow_frame && self.hosted_runtime {
            let staged = func.params.iter().take(ARG_REGS.len())
                .filter(|(v, _)| use_counts.contains_key(v) && volatile(v)).count();
            let result = func.blocks.iter().any(|bb| matches!(bb.term, Terminator::Return(v) if volatile(&v)));
            max_temp_bytes = max_temp_bytes.max(staged.max(usize::from(result)) as u32 * 8);
        }
        let shadow_header_bytes = if use_shadow_frame { std::mem::size_of::<GcShadowFrame>() as u32 } else { 0 };
        let shadow_bytes = shadow_header_bytes + ra.gc_shadow_count as u32 * 8;
        let mut saved_mask = 0u32;
        for loc in slots.values() {
            if let Location::Reg(reg @ 19..=28) = *loc {
                saved_mask |= 1 << reg;
            }
        }
        let saved_bytes = saved_mask.count_ones() * 8;
        let temp_base = ra.frame_bytes + saved_bytes;
        let mut slice_len_base = temp_base + max_temp_bytes;
        let shadow_base = slice_len_base + slice_slots * 8;
        let local_bytes = (shadow_base + shadow_bytes).next_multiple_of(16);
        let incoming = stack_arg_bytes(param_words);
        let widest_tail = func.blocks.iter().filter_map(|block| match &block.term {
            Terminator::TailCallDirect { args, .. } => Some(stack_arg_bytes(self.direct_arity(args, &val_types))),
            Terminator::TailCallIndirect { args, .. } => Some(stack_arg_bytes(args.len() + 1)),
            _ => None,
        }).max().unwrap_or(0);
        let growth = widest_tail.saturating_sub(incoming);
        let record = needs_record || use_shadow_frame || (self.locations.is_some() && local_bytes + growth >= 4096);
        let frame = A64Frame {
            bytes: local_bytes + growth.saturating_sub(u32::from(record) * 16),
            incoming,
            saved_mask,
            record,
        };
        self.emit_prologue(frame);
        if (self.has_runtime || !func.is_closure_fn)
            && let [LoopVectorIdiom::U64AffineTransform { dst, src, backward, scale, bias, .. }] =
                func.vector_idioms.as_slice()
            && func.params.len() == 2
            && let Some(dst_index) = func.params.iter().position(|(value, _)| value == dst)
            && func.params[1 - dst_index].0 == *src
        {
            let simd_start = self.words.len() * 4;
            self.emit_neon_u64_affine(dst_index, *backward, *scale, *bias, frame);
            self.record_simd(func, simd_start);
        }

        let stack_slot = |off: u32| Location::StackSlot(-((off - saved_bytes + 8) as i32));
        for &(i, v) in &ra.gc_shadow_vals {
            let off = shadow_base + shadow_header_bytes + i as u32 * 8;
            slots.insert(v, stack_slot(off));
        }
        if use_shadow_frame {
            self.emit_mov_imm64(9, 0);
            self.emit_stack(false, 9, shadow_base + 16);
            for i in 0..ra.gc_shadow_count as u32 {
                self.emit_stack(false, 9, shadow_base + shadow_header_bytes + i * 8);
            }
            self.emit_mov_imm64(9, ra.gc_shadow_count as u64);
            self.emit_stack(false, 9, shadow_base + 8);
        }
        let mut val_def_pc: HashMap<ValueId, usize> = HashMap::new();
        let mut val_end_pc: HashMap<ValueId, usize> = HashMap::new();
        if let Some(locations) = &mut self.locations {
            for (idx, &(pv, ref pty)) in func.params.iter().enumerate() {
                let pname = func.param_names.get(idx).map(String::as_str).unwrap_or("");
                if !pname.is_empty() {
                    let loc = slots.get(&pv).filter(|_| use_counts.contains_key(&pv))
                        .map_or(DebugLoc::None, |&loc| frame.debug_loc(loc));
                    locations.add_typed_param(pname, DebugType::from_ir(pty), loc);
                }
            }
        }

        let mut pending = Vec::new();
        let mut staged = temp_base;
        let mut word = 0;
        for &(pv, ref ty) in &func.params {
            let slice = !self.has_runtime && matches!(ty, Type::Slice(_) | Type::ReadSlice(_));
            let idx = word;
            word += 1 + usize::from(slice);
            if !use_counts.contains_key(&pv) {
                continue;
            }
            let mut assign = |i: usize, dst: Location| {
                let mut src = if let Some(&reg) = ARG_REGS.get(i) {
                    Location::Reg(reg)
                } else {
                    stack_slot(frame.arg_base() + (i - ARG_REGS.len()) as u32 * 8)
                };
                if !matches!(dst, Location::Reg(0..=15)) {
                    self.emit_move(dst, src, saved_bytes);
                    return;
                }
                if use_shadow_frame && let Location::Reg(reg) = src {
                    if self.hosted_runtime {
                        self.emit_stack(false, reg, staged);
                        src = stack_slot(staged);
                        staged += 8;
                    } else if reg == 0 {
                        self.emit_mov_rr(11, 0);
                        src = Location::Reg(11);
                    }
                }
                if src != dst {
                    pending.push((src, dst));
                }
            };
            if let Some(&loc) = slots.get(&pv) {
                assign(idx, loc);
            }
            if slice {
                let len = *slice_len_loc.entry(pv).or_insert_with(|| {
                    let off = slice_len_base;
                    slice_len_base += 8;
                    stack_slot(off)
                });
                assign(idx + 1, len);
            }
        }
        if use_shadow_frame {
            self.emit_add_sp_imm(0, shadow_base);
            self.emit_runtime_call(RuntimeHelper::ShadowPush);
        }
        schedule_moves(&mut pending, Location::Reg(17), |dst, src| self.emit_move(dst, src, saved_bytes));
        for &(pv, ref ty) in &func.params {
            if let Type::Int(w) = ty && w.bits() < 64 && use_counts.contains_key(&pv) {
                let loc = slots[&pv];
                let reg = self.load_location(loc, 10, saved_bytes);
                self.emit_extend(reg, reg, *w);
                self.store_result(loc, reg, saved_bytes);
            }
        }
        let operands = A64Operands { slots: &slots, types: &val_types, slice_lengths: &slice_len_loc, frame };

        let shadow_maps = use_shadow_frame.then(|| {
            shadow_maps_with_skip(func, &ra.rpo, &ra.gc_shadow_vals, &pre_skip, Some(&aarch64_inline))
        });

        // Post-regalloc adjacent 8-byte LoadField -> LDP fusion (requires finalized `slots`).
        for bb in &func.blocks {
            let mut idx = 0usize;
            while idx + 1 < bb.insts.len() {
                let inst = &bb.insts[idx];
                let next = &bb.insts[idx + 1];
                let has_sm = shadow_maps.as_ref().is_some_and(|m| {
                    m.sites.contains_key(&(bb.id, idx)) || m.sites.contains_key(&(bb.id, idx + 1))
                });
                if !has_sm
                    && !skipped_insts.contains(&inst.result)
                    && !skipped_insts.contains(&next.result)
                    && let (
                        InstOp::LoadField { obj: o1, offset: off1, .. },
                        InstOp::LoadField { obj: o2, offset: off2, .. },
                    ) = (&inst.op, &next.op)
                {
                    let byte_off = *off1 + 16;
                    if o1 == o2 && off1 % 8 == 0 && *off2 == *off1 + 8 && byte_off <= 504 {
                        let d1 = Self::pair_reg(slots.get(&inst.result).copied().unwrap_or(Location::Reg(10)), 10);
                        let d2 = Self::pair_reg(slots.get(&next.result).copied().unwrap_or(Location::Reg(11)), 11);
                        if d1 != d2 {
                            fused_ldps.insert(inst.result, (*o1, byte_off, next.result));
                            skipped_insts.insert(next.result);
                            idx += 2;
                            continue;
                        }
                    }
                }
                idx += 1;
            }
        }

        let scheduled = loop_block_order(func, &ra.rpo, &ra.loops);
        let block_order = scheduled.as_deref().unwrap_or(&ra.rpo);
        let mut loop_align_targets: HashSet<BlockId> = HashSet::new();
        for lp in &ra.loops {
            if let Some(&first_in_loop) = block_order.iter().find(|b| lp.body.contains(b)) {
                loop_align_targets.insert(first_in_loop);
            }
        }
        let mut shadow_patches: Vec<(usize, usize)> = Vec::new();
        let mut bb_words: HashMap<BlockId, usize> = HashMap::new();
        let mut bb_patches: Vec<(usize, BlockId, Option<u8>)> = Vec::new();
        for (bidx, &bid) in block_order.iter().enumerate() {
            let next_bb = block_order.get(bidx + 1).copied();
            let bb = func.block(bid);
            if static_executable && bb.params.iter().any(|(_, ty)| !supports_scalar_type(ty)) {
                return Err(format!("unsupported AArch64 block parameter in `{}`", func.name));
            }
            // Align the first block of each loop in emission order (the rotated body) to 16 bytes.
            if loop_align_targets.contains(&bid) {
                while !self.words.len().is_multiple_of(4) {
                    self.emit(0xD503_201F, "nop");
                }
            }
            bb_words.insert(bid, self.words.len());
            if let Some(listing) = &mut self.listing {
                writeln!(listing, "  .bb{}:", bid.0).unwrap();
            }

            for (iidx, inst) in bb.insts.iter().enumerate() {
                if static_executable && !supports_scalar_type(&inst.ty) {
                    return Err(format!("unsupported AArch64 type {:?} in `{}`", inst.ty, func.name));
                }
                if skipped_insts.contains(&inst.result) || folded_consts.contains(&inst.result) {
                    continue;
                }
                let start = self.words.len() * 4;
                if let Some(maps) = &shadow_maps {
                    if let Some(&id) = maps.sites.get(&(bid, iidx)) {
                        self.emit_shadow_map(shadow_base, id, &maps.masks[id], &mut shadow_patches);
                    }
                }
                let loc = slots.get(&inst.result).copied().unwrap_or(Location::Reg(9));
                let dst = Self::result_reg(loc);

                if let Some(&(obj, byte_off, second_res)) = fused_ldps.get(&inst.result) {
                    let loc2 = slots.get(&second_res).copied().unwrap_or(Location::Reg(11));
                    let d1 = Self::pair_reg(loc, 10);
                    let d2 = Self::pair_reg(loc2, 11);
                    let or = self.load_value(obj, &slots, 9, saved_bytes);
                    let imm7 = (byte_off / 8) & 0x7F;
                    let w = 0xA940_0000
                        | (imm7 << 15)
                        | (u32::from(d2) << 10)
                        | (u32::from(or) << 5)
                        | u32::from(d1);
                    self.emit(w, format_args!("ldp x{d1}, x{d2}, [x{or}, #{byte_off}]"));
                    self.store_result(loc, d1, saved_bytes);
                    self.store_result(loc2, d2, saved_bytes);
                    if let Some(locations) = &mut self.locations {
                        locations.record(start, self.words.len() * 4, inst.origin);
                    }
                    continue;
                }
                if let Some(&(a, b, acc)) = fused_madds.get(&inst.result) {
                    let ar = self.load_value(a, &slots, 10, saved_bytes);
                    let br = self.load_value(b, &slots, 11, saved_bytes);
                    let cr = self.load_value(acc, &slots, 16, saved_bytes);
                    let w = 0x9B00_0000
                        | (u32::from(br) << 16)
                        | (u32::from(cr) << 10)
                        | (u32::from(ar) << 5)
                        | u32::from(dst);
                    self.emit(w, format_args!("madd x{dst}, x{ar}, x{br}, x{cr}"));
                    self.store_result(loc, dst, saved_bytes);
                    if let Some(locations) = &mut self.locations {
                        locations.record(start, self.words.len() * 4, inst.origin);
                    }
                    continue;
                }
                if let Some(&(is_add, lhs, imm)) = folded_imm_alu.get(&inst.result) {
                    let lr = self.load_value(lhs, &slots, 10, saved_bytes);
                    if is_add {
                        self.emit(
                            0x9100_0000 | (imm << 10) | (u32::from(lr) << 5) | u32::from(dst),
                            format_args!("add x{dst}, x{lr}, #{imm}"),
                        );
                    } else {
                        self.emit(
                            0xD100_0000 | (imm << 10) | (u32::from(lr) << 5) | u32::from(dst),
                            format_args!("sub x{dst}, x{lr}, #{imm}"),
                        );
                    }
                    self.store_result(loc, dst, saved_bytes);
                    if let Some(locations) = &mut self.locations {
                        locations.record(start, self.words.len() * 4, inst.origin);
                    }
                    continue;
                }

                match &inst.op {
                    InstOp::Const(c) => match c {
                        SsaConst::String(s) if self.object_constants.is_some() => {
                            self.emit_object_constant(ArmObjectConstant::String(s.clone()), dst);
                        }
                        SsaConst::String(s) if self.has_runtime => {
                            let idx = (self.const_base.strings + self.const_pool.strings.len()) as u64;
                            self.const_pool.strings.push(s.clone());
                            self.emit_mov_imm64(0, idx);
                            self.emit_mov_imm64(1, if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 });
                            self.emit_runtime_call(RuntimeHelper::ConstString);
                            self.emit_mov_rr(dst, 0);
                        }
                        SsaConst::BigInt(b) if self.object_constants.is_some() => {
                            let (neg, limbs) = crate::x86_64_bigint::bigint_to_u32_limbs(b);
                            self.emit_object_constant(ArmObjectConstant::BigInt(neg, limbs), dst);
                        }
                        SsaConst::BigInt(b) if self.has_runtime => {
                            let idx = (self.const_base.bigints + self.const_pool.bigints.len()) as u64;
                            self.const_pool.bigints.push(b.clone());
                            self.emit_mov_imm64(0, idx);
                            self.emit_runtime_call(RuntimeHelper::ConstBigInt);
                            self.emit_mov_rr(dst, 0);
                        }
                        SsaConst::FuncRef(fid) if self.object_constants.is_some() => {
                            needed_wrappers.insert(*fid);
                            self.emit_object_constant(ArmObjectConstant::NamedFunction(*fid), dst);
                        }
                        SsaConst::FuncRef(fid) if self.has_runtime => {
                            needed_wrappers.insert(*fid);
                            let patch = self.words.len();
                            self.emit(0x1000_0000, format_args!("adr x0, #0 ; wrapper_f{}", fid.0));
                            self.emit(0xD280_0009, "movz x9, #0");
                            self.emit(0xF2A0_0009, "movk x9, #0, lsl #16");
                            self.emit(0x8B09_0000, "add x0, x0, x9");
                            wrapper_addr_patches.push((patch, *fid));
                            // Pass non-null aligned `sp` for empty bitmap/captures slices to avoid Rust `from_raw_parts` NULL UB.
                            self.emit(0x9100_03E1, "mov x1, sp");
                            self.emit_mov_imm64(2, 0);
                            self.emit(0x9100_03E3, "mov x3, sp");
                            self.emit_mov_imm64(4, if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 });
                            self.emit_runtime_call(RuntimeHelper::AllocClosure);
                            self.emit_mov_rr(dst, 0);
                        }
                        SsaConst::NullRef if self.has_runtime => self.emit_mov_imm64(dst, 0),
                        _ => {
                            let imm: u64 = match c {
                                SsaConst::Unit => 0,
                                SsaConst::Int(v, width) => {
                                    let shift = 64 - width.bits();
                                    (((*v as u64) << shift) as i64 >> shift) as u64
                                }
                                SsaConst::UInt(v, width) => *v & (u64::MAX >> (64 - width.bits())),
                                SsaConst::Bool(b) => *b as u64,
                                SsaConst::Char(ch) => *ch as u64,
                                SsaConst::Float(v, FloatWidth::F32) => u64::from((*v as f32).to_bits()),
                                SsaConst::Float(v, FloatWidth::F64) => v.to_bits(),
                                _ if static_executable || self.has_runtime => {
                                    return Err(format!("unsupported AArch64 literal {c:?} in `{}`", func.name));
                                }
                                _ => 0,
                            };
                            self.emit_mov_imm64(dst, imm);
                        }
                    },
                    InstOp::Copy(src) => {
                        let sr = self.load_value(*src, &slots, 10, saved_bytes);
                        self.emit_mov_rr(dst, sr);
                    }
                    InstOp::Select {
                        cond,
                        then_val,
                        else_val,
                    } => {
                        let cr = self.load_value(*cond, &slots, 10, saved_bytes);
                        let tr = self.load_value(*then_val, &slots, 11, saved_bytes);
                        let er = self.load_value(*else_val, &slots, 16, saved_bytes);
                        let cmp = 0xF100_001F | ((cr as u32) << 5);
                        self.emit(cmp, format_args!("cmp x{cr}, #0"));
                        let csel = 0x9A80_1000
                            | ((er as u32) << 16)
                            | ((tr as u32) << 5)
                            | (dst as u32);
                        self.emit(csel, format_args!("csel x{dst}, x{tr}, x{er}, ne"));
                    }
                    InstOp::AllocRecord { fields, .. } if self.has_runtime => {
                        let bitmap_off = self.emit_aggregate_staging(
                            fields, temp_base, &val_types, &slots, saved_bytes,
                        );
                        self.emit_mov_imm64(0, fields.len() as u64);
                        self.emit_add_sp_imm(1, bitmap_off);
                        self.emit_add_sp_imm(2, temp_base);
                        self.emit_mov_imm64(3, if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 });
                        self.emit_runtime_call(RuntimeHelper::AllocRecord);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::AllocSum { tag, fields, .. } if self.has_runtime => {
                        let bitmap_off = self.emit_aggregate_staging(
                            fields, temp_base, &val_types, &slots, saved_bytes,
                        );
                        self.emit_mov_imm64(0, u64::from(*tag));
                        self.emit_mov_imm64(1, fields.len() as u64);
                        self.emit_add_sp_imm(2, bitmap_off);
                        self.emit_add_sp_imm(3, temp_base);
                        self.emit_mov_imm64(4, if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 });
                        self.emit_runtime_call(RuntimeHelper::AllocSum);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::LoadField { obj, offset, .. } => {
                        let or = self.load_value(*obj, &slots, 10, saved_bytes);
                        self.emit_ldr_offset(dst, or, *offset + 16);
                    }
                    InstOp::StoreField { obj, offset, value, needs_write_barrier } => {
                        let or = self.load_value(*obj, &slots, 10, saved_bytes);
                        let vr = self.load_value(*value, &slots, 11, saved_bytes);
                        self.emit_str_offset(vr, or, *offset + 16);
                        if *needs_write_barrier && self.has_runtime {
                            self.emit_runtime_pair(or, 1, vr);
                            self.emit_runtime_call(RuntimeHelper::WriteBarrier);
                        }
                        self.emit_mov_imm64(dst, 0);
                    }
                    InstOp::LoadTag(obj) => {
                        let or = self.load_value(*obj, &slots, 10, saved_bytes);
                        self.emit_ldr_offset(dst, or, 16);
                    }
                    InstOp::LoadVariantField { obj, index, .. } => {
                        let or = self.load_value(*obj, &slots, 10, saved_bytes);
                        self.emit_ldr_offset(dst, or, 24 + (*index) * 8);
                    }
                    InstOp::MakeClosure { func: tfid, captures }
                        if captures.is_empty() && self.object_constants.is_some() =>
                    {
                        self.emit_object_constant(ArmObjectConstant::ClosureEntry(*tfid), dst);
                    }
                    InstOp::MakeClosure { func: tfid, captures } if self.has_runtime => {
                        let bitmap_off = self.emit_aggregate_staging(
                            captures, temp_base, &val_types, &slots, saved_bytes,
                        );
                        let patch = self.words.len();
                        self.emit(0x1000_0000, format_args!("adr x0, #0 ; f{}", tfid.0));
                        self.emit(0xD280_0009, "movz x9, #0");
                        self.emit(0xF2A0_0009, "movk x9, #0, lsl #16");
                        self.emit(0x8B09_0000, "add x0, x0, x9");
                        func_addr_patches.push((patch, *tfid));
                        self.emit_add_sp_imm(1, bitmap_off);
                        self.emit_mov_imm64(2, captures.len() as u64);
                        self.emit_add_sp_imm(3, temp_base);
                        self.emit_mov_imm64(4, if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 });
                        self.emit_runtime_call(RuntimeHelper::AllocClosure);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::MakeVau {
                        func: vfid,
                        captures,
                        syntax_param_count,
                    } if self.has_runtime => {
                        let bitmap_off = self.emit_aggregate_staging(
                            captures, temp_base, &val_types, &slots, saved_bytes,
                        );
                        let patch = self.words.len();
                        self.emit(0x1000_0000, format_args!("adr x0, #0 ; f{}", vfid.0));
                        self.emit(0xD280_0009, "movz x9, #0");
                        self.emit(0xF2A0_0009, "movk x9, #0, lsl #16");
                        self.emit(0x8B09_0000, "add x0, x0, x9");
                        func_addr_patches.push((patch, *vfid));
                        let shape = (u64::from(*syntax_param_count) << 32) | captures.len() as u64;
                        self.emit_add_sp_imm(1, bitmap_off);
                        self.emit_mov_imm64(2, shape);
                        self.emit_add_sp_imm(3, temp_base);
                        self.emit_mov_imm64(4, if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 });
                        self.emit_runtime_call(RuntimeHelper::MakeVau);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::CaptureEnv { entries } if self.has_runtime => {
                        for (i, (bid, sym, ty, val)) in entries.iter().enumerate() {
                            let ty_idx = (self.const_base.eval_types + self.const_pool.eval_types.len()) as u64;
                            self.const_pool.eval_types.push(ty.clone());
                            let off = temp_base + (i as u32) * 24;
                            let id_pair = u64::from(bid.0) | (u64::from(sym.0) << 32);
                            self.emit_mov_imm64(9, id_pair);
                            self.emit_stack(false, 9, off);
                            self.emit_mov_imm64(9, ty_idx);
                            self.emit_stack(false, 9, off + 8);
                            let vr = self.load_value(*val, &slots, 10, saved_bytes);
                            self.emit_stack(false, vr, off + 16);
                        }
                        self.emit_mov_imm64(0, entries.len() as u64);
                        self.emit_add_sp_imm(1, temp_base);
                        self.emit_runtime_call(RuntimeHelper::CaptureEnv);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::Operate { operative, env, operands } if self.has_runtime => {
                        let idx = (self.const_base.operate_operands + self.const_pool.operate_operands.len()) as u64;
                        self.const_pool.operate_operands.push(operands.clone());
                        let total_slots = operands.len() + 2;
                        let er = self.load_value(*env, &slots, 10, saved_bytes);
                        self.emit_stack(false, er, temp_base + ((total_slots - 1) as u32) * 8);
                        let opr = self.load_value(*operative, &slots, 11, saved_bytes);
                        self.emit_mov_rr(0, opr);
                        self.emit_mov_imm64(1, idx);
                        self.emit_add_sp_imm(2, temp_base);
                        self.emit_runtime_call(RuntimeHelper::PrepareOperate);
                        let outgoing = stack_arg_bytes(total_slots);
                        self.emit_adjust_sp(outgoing, false);
                        for i in 0..total_slots {
                            let off = outgoing + temp_base + (i as u32) * 8;
                            if let Some(&reg) = ARG_REGS.get(i) {
                                self.emit_stack(true, reg, off);
                            } else {
                                self.emit_stack(true, 9, off);
                                self.emit_stack(false, 9, ((i - ARG_REGS.len()) * 8) as u32);
                            }
                        }
                        self.emit_ldr_offset(16, 0, 16); // code_ptr = [closure + 16]
                        self.emit(0xD63F_0200, "blr x16");
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::LoadCapture { env_ptr, index } => {
                        let er = self.load_value(*env_ptr, &slots, 10, saved_bytes);
                        self.emit_ldr_offset(dst, er, 24 + (*index) * 8);
                    }
                    InstOp::PatchClosureCapture { closure, index, value } if self.has_runtime => {
                        let cr = self.load_value(*closure, &slots, 10, saved_bytes);
                        let vr = self.load_value(*value, &slots, 11, saved_bytes);
                        self.emit_runtime_pair(cr, 2, vr);
                        self.emit_mov_imm64(1, u64::from(*index));
                        self.emit_runtime_call(RuntimeHelper::PatchClosure);
                        self.emit_mov_imm64(dst, 0);
                    }
                    InstOp::CallIndirect { callee, args, .. } => {
                        self.emit_call_args(&operands, &mut pending, Some(*callee), args, false);
                        self.emit_ldr_offset(16, 0, 16); // code_ptr = [closure + 16]
                        self.emit(0xD63F_0200, "blr x16");
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::Box { value, .. } if self.has_runtime => {
                        let vr = self.load_value(*value, &slots, 10, saved_bytes);
                        self.emit_mov_rr(1, vr);
                        let src_ty = val_types.get(value).cloned().unwrap_or(Type::Unit);
                        let _ = self.emit_type_tag(&src_ty, 0, type_tags);
                        self.emit_mov_imm64(2, if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 });
                        self.emit_runtime_call(RuntimeHelper::Box);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::Expect { value, .. } if self.has_runtime => {
                        // Fast inline type-tag check on NativeAnyBox `[+8: type_tag | +16: payload]`
                        let vr = self.load_value(*value, &slots, 10, saved_bytes);
                        self.emit_ldr_offset(11, vr, 8);
                        let mask = self.emit_type_tag(&inst.ty, 9, type_tags);
                        if mask == u64::MAX {
                            self.emit_cmp(11, 9);
                            let ok_branch = self.words.len();
                            self.emit(0x5400_0000, "b.eq .expect_ok");
                            self.emit_trap_call(NativeTrapCode::TypeMismatch, 9, Some(11));
                            let ok_target = self.words.len();
                            let d = (ok_target as i64 - ok_branch as i64) as u32;
                            self.words[ok_branch] = 0x5400_0000 | ((d & 0x7FFFF) << 5);
                        } else {
                            self.emit_xrr(0xCA00_0000, "eor", 8, 9, 11);
                            self.emit_mov_imm64(11, mask);
                            self.emit(0xEA00_001F | (11 << 16) | (8 << 5), "tst x8, x11");
                            let ok_branch = self.words.len();
                            self.emit(0x5400_0000, "b.eq .expect_ok");
                            self.emit_ldr_offset(11, vr, 8);
                            self.emit_trap_call(NativeTrapCode::TypeMismatch, 9, Some(11));
                            let ok_target = self.words.len();
                            let d = (ok_target as i64 - ok_branch as i64) as u32;
                            self.words[ok_branch] = 0x5400_0000 | ((d & 0x7FFFF) << 5);
                        }
                        self.emit_ldr_offset(dst, vr, 16);
                    }
                    InstOp::TryCast { value, target_ty } if self.has_runtime => {
                        let vr = self.load_value(*value, &slots, 10, saved_bytes);
                        self.emit_mov_rr(0, vr);
                        let _ = self.emit_type_tag(target_ty, 1, type_tags);
                        self.emit_mov_imm64(2, if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 });
                        self.emit_runtime_call(RuntimeHelper::TryCast);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::TryCatch { body_closure, handler_closure, error_type } if self.has_runtime => {
                        let br = self.load_value(*body_closure, &slots, 10, saved_bytes);
                        let hr = self.load_value(*handler_closure, &slots, 11, saved_bytes);
                        self.emit_runtime_pair(br, 1, hr);
                        if *error_type == Type::Any {
                            self.emit_mov_imm64(2, 0);
                        } else {
                            let _ = self.emit_type_tag(error_type, 2, type_tags);
                        }
                        self.emit_bl_trampoline(self.trampolines.try_enter);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::WithDelimiter { body_closure } if self.has_runtime => {
                        let br = self.load_value(*body_closure, &slots, 10, saved_bytes);
                        self.emit_mov_rr(0, br);
                        self.emit_bl_trampoline(self.trampolines.with_delimiter);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::CallCC { receiver_closure } if self.has_runtime => {
                        let rr = self.load_value(*receiver_closure, &slots, 10, saved_bytes);
                        self.emit_mov_rr(0, rr);
                        let site = (inst.origin.0 & 0x7FFF_FFFF)
                            | if type_is_gc_heap_ref(&inst.ty) { 0x8000_0000 } else { 0 };
                        self.emit_mov_imm64(1, site as u64);
                        self.emit_bl_trampoline(self.trampolines.call_cc);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::PushExtent { enter, exit, protected } if self.has_runtime => {
                        let er = self.load_value(*enter, &slots, 10, saved_bytes);
                        let xr = self.load_value(*exit, &slots, 11, saved_bytes);
                        self.emit_runtime_pair(er, 1, xr);
                        self.emit_mov_imm64(2, u64::from(*protected));
                        self.emit_runtime_call(RuntimeHelper::PushExtent);
                        self.emit_mov_imm64(dst, 0);
                    }
                    InstOp::PopExtent if self.has_runtime => {
                        self.emit_runtime_call(RuntimeHelper::PopExtent);
                        self.emit_mov_imm64(dst, 0);
                    }
                    InstOp::EnterScratch { elem_stride, len } if self.has_runtime => {
                        let lr = self.load_value(*len, &slots, 10, saved_bytes);
                        self.emit_mov_rr(1, lr);
                        self.emit_mov_imm64(0, u64::from(*elem_stride));
                        self.emit_runtime_call(RuntimeHelper::EnterScratch);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::ExitScratch if self.has_runtime => {
                        self.emit_runtime_call(RuntimeHelper::ExitScratch);
                        self.emit_mov_imm64(dst, 0);
                    }
                    InstOp::SliceLen(sv) if self.has_runtime => {
                        let sr = self.load_value(*sv, &slots, 10, saved_bytes);
                        self.emit_ldr_offset(dst, sr, 8);
                    }
                    InstOp::SliceLen(sv) if !static_executable => {
                        if let Some(&loc) = slice_len_loc.get(sv) {
                            self.emit_move(Location::Reg(dst), loc, saved_bytes);
                        }
                    }
                    InstOp::SliceDataPtr { slice, .. } if self.has_runtime => {
                        let sr = self.load_value(*slice, &slots, 10, saved_bytes);
                        match val_types.get(slice) {
                            Some(Type::Slice(_) | Type::ReadSlice(_) | Type::FrozenBuffer(_)) => {
                                self.emit_ldr_offset(dst, sr, 16);
                            }
                            _ => self.emit_add_imm(dst, sr, 16),
                        }
                    }
                    InstOp::SliceDataPtr { slice, .. } if !static_executable => {
                        let sr = self.load_value(*slice, &slots, 10, saved_bytes);
                        self.emit_mov_rr(dst, sr);
                    }
                    InstOp::CheckedLoad { slice, index, elem_ty } => {
                        let elem_stride = native_element_stride(elem_ty);
                        let sr = self.load_value(*slice, &slots, 10, saved_bytes);
                        let ir = self.load_value(*index, &slots, 11, saved_bytes);
                        if let Some(&loc) = slice_len_loc.get(slice) {
                            self.emit_move(Location::Reg(9), loc, saved_bytes);
                        } else {
                            self.emit_ldr_offset(9, sr, 8); // len
                        }
                        self.emit_cmp(ir, 9);
                        let ok = self.words.len();
                        self.emit(0x5400_0003, "b.lo .in_bounds"); // patched below
                        self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, ir, Some(9));
                        let ok_target = self.words.len();
                        let d = (ok_target as i64 - ok as i64) as u32;
                        self.words[ok] = 0x5400_0003 | ((d & 0x7FFFF) << 5);
                        if slice_len_loc.contains_key(slice) {
                            self.emit_mov_rr(10, sr);
                        } else {
                            match val_types.get(slice) {
                                Some(Type::Slice(_) | Type::ReadSlice(_) | Type::FrozenBuffer(_)) => {
                                    self.emit_ldr_offset(10, sr, 16);
                                }
                                _ => self.emit_add_imm(10, sr, 16),
                            }
                        }
                        self.emit_load_element(dst, 10, ir, elem_stride, &inst.ty);
                        if self.has_runtime
                            && (type_is_gc_heap_ref(elem_ty)
                                || matches!(elem_ty, Type::FrozenBuffer(_) | Type::BigInt))
                        {
                            let ok_nn = self.words.len();
                            self.emit(0xB500_0000 | (dst as u32), "cbnz dst, .non_null");
                            self.emit_trap_call(NativeTrapCode::NullReference, dst, None);
                            let ok_nn_target = self.words.len();
                            let d_nn = (ok_nn_target as i64 - ok_nn as i64) as u32;
                            self.words[ok_nn] = 0xB500_0000 | ((d_nn & 0x7FFFF) << 5) | (dst as u32);
                        }
                    }
                    InstOp::CheckedStore { slice, index, value, elem_ty } => {
                        let elem_stride = native_element_stride(elem_ty);
                        let sr = self.load_value(*slice, &slots, 10, saved_bytes);
                        let ir = self.load_value(*index, &slots, 11, saved_bytes);
                        let vr = self.load_value(*value, &slots, 16, saved_bytes);
                        if let Some(&loc) = slice_len_loc.get(slice) {
                            self.emit_move(Location::Reg(9), loc, saved_bytes);
                        } else {
                            self.emit_ldr_offset(9, sr, 8);
                        }
                        self.emit_cmp(ir, 9);
                        let ok = self.words.len();
                        self.emit(0x5400_0003, "b.lo .in_bounds");
                        self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, ir, Some(9));
                        let ok_target = self.words.len();
                        let d = (ok_target as i64 - ok as i64) as u32;
                        self.words[ok] = 0x5400_0003 | ((d & 0x7FFFF) << 5);
                        if slice_len_loc.contains_key(slice) {
                            self.emit_mov_rr(9, sr);
                        } else {
                            match val_types.get(slice) {
                                Some(Type::Slice(_) | Type::ReadSlice(_) | Type::FrozenBuffer(_)) => {
                                    self.emit_ldr_offset(9, sr, 16);
                                }
                                _ => self.emit_add_imm(9, sr, 16),
                            }
                        }
                        self.emit_store_element(9, ir, vr, elem_stride);
                        if self.has_runtime
                            && val_types.get(value).is_some_and(|t| {
                                type_is_gc_heap_ref(t)
                                    || matches!(t, Type::Slice(_) | Type::ReadSlice(_) | Type::FrozenBuffer(_) | Type::BigInt)
                            })
                        {
                            self.emit_runtime_pair(sr, 1, vr);
                            if matches!(val_types.get(slice), Some(Type::Slice(_) | Type::ReadSlice(_))) {
                                self.emit_ldr_offset(0, 0, 24);
                            }
                            self.emit_runtime_call(RuntimeHelper::WriteBarrier);
                        }
                        self.emit_mov_imm64(dst, 0);
                    }
                    InstOp::UncheckedLoad {
                        base_ptr,
                        index,
                        elem_stride,
                        elem_ty,
                    } if self.has_runtime || !static_executable => {
                        let br = self.load_value(*base_ptr, &slots, 10, saved_bytes);
                        let ir = self.load_value(*index, &slots, 11, saved_bytes);
                        self.emit_load_element(dst, br, ir, *elem_stride, &inst.ty);
                        if self.has_runtime
                            && (type_is_gc_heap_ref(elem_ty)
                                || matches!(elem_ty, Type::FrozenBuffer(_) | Type::BigInt))
                        {
                            let ok_nn = self.words.len();
                            self.emit(0xB500_0000 | (dst as u32), "cbnz dst, .non_null");
                            self.emit_trap_call(NativeTrapCode::NullReference, dst, None);
                            let ok_nn_target = self.words.len();
                            let d_nn = (ok_nn_target as i64 - ok_nn as i64) as u32;
                            self.words[ok_nn] = 0xB500_0000 | ((d_nn & 0x7FFFF) << 5) | (dst as u32);
                        }
                    }
                    InstOp::UncheckedStore {
                        base_ptr,
                        index,
                        value,
                        elem_stride,
                        ..
                    } if self.has_runtime || !static_executable => {
                        let br = self.load_value(*base_ptr, &slots, 10, saved_bytes);
                        let ir = self.load_value(*index, &slots, 11, saved_bytes);
                        let vr = self.load_value(*value, &slots, 16, saved_bytes);
                        self.emit_store_element(br, ir, vr, *elem_stride);
                    }
                    InstOp::Intrinsic { op: Intrinsic::Eval, args } if self.has_runtime && args.len() == 2 => {
                        let expr_r = self.load_value(args[0], &slots, 10, saved_bytes);
                        let env_r = self.load_value(args[1], &slots, 11, saved_bytes);
                        self.emit_runtime_pair(expr_r, 1, env_r);
                        self.emit_add_sp_imm(2, temp_base);
                        self.emit_mov_imm64(3, matches!(val_types.get(&args[0]), Some(Type::Datum)) as u64);
                        self.emit_runtime_call(RuntimeHelper::PrepareEval);
                        self.emit_mov_rr(16, 0);
                        self.emit_stack(true, 0, temp_base);
                        self.emit(0xD63F_0200, "blr x16");
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::Intrinsic { op: Intrinsic::BufAsReadSlice, args }
                        if self.has_runtime && matches!(val_types.get(&args[0]), Some(Type::Slice(_))) =>
                    {
                        let sr = self.load_value(args[0], &slots, 10, saved_bytes);
                        self.emit_mov_rr(dst, sr);
                    }
                    InstOp::Intrinsic { op, args } => {
                        if let Some(lowering) = ScalarOp::select(*op, args.iter().map(|v| &val_types[v]), &inst.ty) {
                            let [a, b, c] = [0, 1, 2].map(|i| {
                                args.get(i).map_or(31, |v| self.load_value(*v, &slots, [10, 11, 16][i], saved_bytes))
                            });
                            self.emit_scalar(lowering, dst, a, b, c);
                        } else if self.has_runtime
                            && matches!(
                                *op,
                                Intrinsic::V4U64Add
                                    | Intrinsic::V4F64Add
                                    | Intrinsic::V4F64Mul
                                    | Intrinsic::V4F64Fma
                            )
                        {
                            // Hardware NEON 2D SIMD for 4-lane U64/F64 vectors (including mandatory FMLA).
                            let extra = intrinsic_extra_info(Intrinsic::BufNewZeroed, &inst.ty, &[], &val_types);
                            let site = if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 };
                            let op_and_site = (Intrinsic::BufNewZeroed as u32 as u64) | (site << 32);
                            self.emit_mov_imm64(9, 4);
                            self.emit_stack(false, 9, temp_base);
                            self.emit_mov_imm64(0, op_and_site);
                            self.emit_mov_imm64(1, 1);
                            self.emit_add_sp_imm(2, temp_base);
                            self.emit_mov_imm64(3, extra);
                            self.emit_runtime_call(RuntimeHelper::Intrinsic);
                            // x0 = fresh 4-element Array; reload GC-rooted input arrays.
                            let ar = self.load_value(args[0], &slots, 10, saved_bytes);
                            let br = self.load_value(args[1], &slots, 11, saved_bytes);
                            self.emit(0x3DC0_0400 | (u32::from(ar) << 5) | 0, "ldr q0, [xa, #16]");
                            self.emit(0x3DC0_0400 | (u32::from(br) << 5) | 1, "ldr q1, [xb, #16]");
                            self.emit(0x3DC0_0800 | (u32::from(ar) << 5) | 2, "ldr q2, [xa, #32]");
                            self.emit(0x3DC0_0800 | (u32::from(br) << 5) | 3, "ldr q3, [xb, #32]");
                            match *op {
                                Intrinsic::V4U64Add => {
                                    self.emit(0x4EE0_8400 | (1 << 16) | (0 << 5) | 0, "add v0.2d, v0.2d, v1.2d");
                                    self.emit(0x4EE0_8400 | (3 << 16) | (2 << 5) | 2, "add v2.2d, v2.2d, v3.2d");
                                    self.emit(0x3D80_0400 | (0 << 5) | 0, "str q0, [x0, #16]");
                                    self.emit(0x3D80_0800 | (0 << 5) | 2, "str q2, [x0, #32]");
                                }
                                Intrinsic::V4F64Add => {
                                    self.emit(0x4E60_D400 | (1 << 16) | (0 << 5) | 0, "fadd v0.2d, v0.2d, v1.2d");
                                    self.emit(0x4E60_D400 | (3 << 16) | (2 << 5) | 2, "fadd v2.2d, v2.2d, v3.2d");
                                    self.emit(0x3D80_0400 | (0 << 5) | 0, "str q0, [x0, #16]");
                                    self.emit(0x3D80_0800 | (0 << 5) | 2, "str q2, [x0, #32]");
                                }
                                Intrinsic::V4F64Mul => {
                                    self.emit(0x6E60_DC00 | (1 << 16) | (0 << 5) | 0, "fmul v0.2d, v0.2d, v1.2d");
                                    self.emit(0x6E60_DC00 | (3 << 16) | (2 << 5) | 2, "fmul v2.2d, v2.2d, v3.2d");
                                    self.emit(0x3D80_0400 | (0 << 5) | 0, "str q0, [x0, #16]");
                                    self.emit(0x3D80_0800 | (0 << 5) | 2, "str q2, [x0, #32]");
                                }
                                Intrinsic::V4F64Fma => {
                                    let cr = self.load_value(args[2], &slots, 9, saved_bytes);
                                    self.emit(0x3DC0_0400 | (u32::from(cr) << 5) | 4, "ldr q4, [xc, #16]");
                                    self.emit(0x3DC0_0800 | (u32::from(cr) << 5) | 5, "ldr q5, [xc, #32]");
                                    self.emit(0x4E60_CC00 | (1 << 16) | (0 << 5) | 4, "fmla v4.2d, v0.2d, v1.2d");
                                    self.emit(0x4E60_CC00 | (3 << 16) | (2 << 5) | 5, "fmla v5.2d, v2.2d, v3.2d");
                                    self.emit(0x3D80_0400 | (0 << 5) | 4, "str q4, [x0, #16]");
                                    self.emit(0x3D80_0800 | (0 << 5) | 5, "str q5, [x0, #32]");
                                }
                                _ => unreachable!(),
                            }
                            self.emit_mov_rr(dst, 0);
                        } else if self.has_runtime {
                            if *op == Intrinsic::SliceSub {
                                let sr = self.load_value(args[0], &slots, 10, saved_bytes);
                                self.emit_ldr_offset(9, sr, 8); // len
                                let start_r = self.load_value(args[1], &slots, 11, saved_bytes);
                                let end_r = self.load_value(args[2], &slots, 16, saved_bytes);
                                self.emit_cmp(start_r, end_r);
                                let rev = self.words.len();
                                self.emit(0x5400_0008, "b.hi .oob");
                                self.emit_cmp(end_r, 9);
                                let valid = self.words.len();
                                self.emit(0x5400_0009, "b.ls .ok");
                                let oob_w = self.words.len();
                                let d1 = (oob_w as i64 - rev as i64) as u32;
                                self.words[rev] = 0x5400_0008 | ((d1 & 0x7FFFF) << 5);
                                self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, end_r, Some(9));
                                let ok_w = self.words.len();
                                let d2 = (ok_w as i64 - valid as i64) as u32;
                                self.words[valid] = 0x5400_0009 | ((d2 & 0x7FFFF) << 5);
                            }
                            for (i, &av) in args.iter().enumerate() {
                                let vr = self.load_value(av, &slots, 10, saved_bytes);
                                self.emit_stack(false, vr, temp_base + (i as u32) * 8);
                            }
                            let site = if self.alloc_profiling { u64::from(inst.origin.0) } else { 0 };
                            let op_and_site = (*op as u32 as u64) | (site << 32);
                            self.emit_mov_imm64(0, op_and_site);
                            self.emit_mov_imm64(1, args.len() as u64);
                            self.emit_add_sp_imm(2, temp_base);
                            if *op == Intrinsic::StructuralEq && !args.is_empty() {
                                let _ = self.emit_type_tag(&val_types[&args[0]], 3, type_tags);
                            } else {
                                let extra = intrinsic_extra_info(*op, &inst.ty, args, &val_types);
                                self.emit_mov_imm64(3, extra);
                            }
                            self.emit_runtime_call(RuntimeHelper::Intrinsic);
                            self.emit_mov_rr(dst, 0);
                        } else if static_executable {
                            return Err(format!("unsupported AArch64 intrinsic {op:?} in `{}`", func.name));
                        }
                    }
                    InstOp::CallDirect { func: target_f, args } => {
                        self.emit_call_args(&operands, &mut pending, None, args, false);
                        let widx = self.words.len();
                        self.emit(0x9400_0000, format_args!("bl f{}", target_f.0));
                        call_patches.push((widx, *target_f, DirectRelocKind::Call));
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::LoadGlobal(bid) if global_relocations.is_some() => {
                        if inst.ty == Type::Unit {
                            self.emit_mov_imm64(dst, 0);
                        } else if self.has_runtime {
                            let offset = self.words.len() * 4;
                            self.emit(0xD280_0000, format_args!("movz x0, #g{}", bid.0));
                            global_relocations.as_deref_mut().unwrap().push((offset, *bid));
                            self.emit_runtime_call(RuntimeHelper::LoadGlobal);
                            self.emit_mov_rr(dst, 0);
                        } else if supports_scalar_type(&inst.ty) {
                            let offset = self.emit_global_access(*bid, true, dst);
                            global_relocations.as_deref_mut().unwrap().push((offset, *bid));
                        } else {
                            return Err(format!("unsupported AArch64 scalar global {} in `{}`", bid.0, func.name));
                        }
                    }
                    InstOp::LoadGlobal(bid) if self.has_runtime => {
                        self.emit_mov_imm64(0, u64::from(bid.0));
                        self.emit_runtime_call(RuntimeHelper::LoadGlobal);
                        self.emit_mov_rr(dst, 0);
                    }
                    InstOp::StoreGlobal(bid, value) if global_relocations.is_some() => {
                        if inst.ty != Type::Unit {
                            return Err(format!("AArch64 global store {} must return Unit in `{}`", bid.0, func.name));
                        }
                        match val_types.get(value) {
                            Some(Type::Unit) => {}
                            Some(ty) if self.has_runtime => {
                                let vr = self.load_value(*value, &slots, 10, saved_bytes);
                                let is_ref = flisp_ir::type_is_gc_heap_ref(ty) as u64;
                                self.emit_mov_rr(1, vr);
                                self.emit_mov_imm64(2, is_ref);
                                let offset = self.words.len() * 4;
                                self.emit(0xD280_0000, format_args!("movz x0, #g{}", bid.0));
                                global_relocations.as_deref_mut().unwrap().push((offset, *bid));
                                self.emit_runtime_call(RuntimeHelper::StoreGlobal);
                            }
                            Some(ty) if supports_scalar_type(ty) => {
                                let src = self.load_value(*value, &slots, 10, saved_bytes);
                                let offset = self.emit_global_access(*bid, false, src);
                                global_relocations.as_deref_mut().unwrap().push((offset, *bid));
                            }
                            _ => return Err(format!("unsupported AArch64 scalar global store {} in `{}`", bid.0, func.name)),
                        }
                        self.emit_mov_imm64(dst, 0);
                    }
                    InstOp::StoreGlobal(bid, value) if self.has_runtime => {
                        let vr = self.load_value(*value, &slots, 10, saved_bytes);
                        let is_ref = val_types.get(value).is_some_and(flisp_ir::type_is_gc_heap_ref) as u64;
                        self.emit_mov_rr(1, vr);
                        self.emit_mov_imm64(0, u64::from(bid.0));
                        self.emit_mov_imm64(2, is_ref);
                        self.emit_runtime_call(RuntimeHelper::StoreGlobal);
                        self.emit_mov_imm64(dst, 0);
                    }
                    InstOp::LoadGlobal(bid) | InstOp::StoreGlobal(bid, _) => {
                        return Err(format!("AArch64 global {} requires an object linker", bid.0));
                    }
                    op if static_executable || self.has_runtime => {
                        return Err(format!("unsupported AArch64 instruction {op:?} in `{}`", func.name));
                    }
                    _ => {}
                }
                self.store_result(loc, dst, saved_bytes);
                if let Some(locations) = &mut self.locations {
                    let end = self.words.len() * 4;
                    locations.record(start, end, inst.origin);
                    val_def_pc.entry(inst.result).or_insert(end);
                    val_end_pc.entry(inst.result).and_modify(|e| *e = (*e).max(end)).or_insert(end);
                    visit_inst_operands(&inst.op, |u| {
                        val_end_pc.entry(u).and_modify(|e| *e = (*e).max(end)).or_insert(end);
                    });
                }
            }

            let term_start = self.words.len() * 4;
            if let Some(maps) = &shadow_maps {
                if let Some(&id) = maps.sites.get(&(bid, bb.insts.len())) {
                    self.emit_shadow_map(shadow_base, id, &maps.masks[id], &mut shadow_patches);
                }
            }
            match &bb.term {
                Terminator::Return(v) => {
                    let result = slots[v];
                    if use_shadow_frame {
                        if self.hosted_runtime && let Location::Reg(reg @ 0..=15) = result {
                            self.emit_stack(false, reg, temp_base);
                            self.emit_runtime_call(RuntimeHelper::ShadowPop);
                            self.emit_stack(true, 0, temp_base);
                        } else {
                            self.emit_runtime_call(RuntimeHelper::ShadowPop);
                            self.emit_move(Location::Reg(0), result, saved_bytes);
                        }
                    } else {
                        self.emit_move(Location::Reg(0), result, saved_bytes);
                    }
                    self.emit_epilogue(frame, 0);
                    self.emit(0xD65F_03C0, "ret");
                }
                Terminator::Jump { target, args } => {
                    self.emit_edge_moves(args, &func.block(*target).params, &slots, saved_bytes, &mut pending);
                    if next_bb != Some(*target) {
                        self.emit_block_branch(*target, &mut bb_patches);
                    }
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                    then_args,
                    else_args,
                } => {
                    if let Some(&(fp, ccode, cname, lhs, rhs)) = fused_cmps.get(cond) {
                        if let Some(w) = fp {
                            let lr = self.load_value(lhs, &slots, 10, saved_bytes);
                            let rr = self.load_value(rhs, &slots, 11, saved_bytes);
                            let (fmt, fp_name, _) = fp_format(w);
                            self.emit_fp_mov(w, true, lr, 0);
                            self.emit_fp_mov(w, true, rr, 1);
                            self.emit(0x1E21_2000 | fmt, format_args!("fcmp {fp_name}0, {fp_name}1"));
                        } else if folded_consts.contains(&rhs) {
                            let lr = self.load_value(lhs, &slots, 10, saved_bytes);
                            self.emit_cmp_imm(lr, small_consts[&rhs], false);
                        } else {
                            let lr = self.load_value(lhs, &slots, 10, saved_bytes);
                            let rr = self.load_value(rhs, &slots, 11, saved_bytes);
                            self.emit_cmp(lr, rr);
                        }
                        let inv = ccode ^ 1;
                        if next_bb == Some(*else_bb) && else_args.is_empty() && then_args.is_empty() {
                            self.emit_block_bcond(ccode, cname, *then_bb, &mut bb_patches);
                        } else if next_bb == Some(*then_bb) && then_args.is_empty() && else_args.is_empty() {
                            self.emit_block_bcond(inv, "inv", *else_bb, &mut bb_patches);
                        } else if else_args.is_empty() && then_args.is_empty() {
                            self.emit_block_bcond(ccode, cname, *then_bb, &mut bb_patches);
                            self.emit_block_branch(*else_bb, &mut bb_patches);
                        } else if else_args.is_empty() {
                            self.emit_block_bcond(inv, "inv", *else_bb, &mut bb_patches);
                            self.emit_edge_moves(then_args, &func.block(*then_bb).params, &slots, saved_bytes, &mut pending);
                            if next_bb != Some(*then_bb) {
                                self.emit_block_branch(*then_bb, &mut bb_patches);
                            }
                        } else if then_args.is_empty() {
                            self.emit_block_bcond(ccode, cname, *then_bb, &mut bb_patches);
                            self.emit_edge_moves(else_args, &func.block(*else_bb).params, &slots, saved_bytes, &mut pending);
                            if next_bb != Some(*else_bb) {
                                self.emit_block_branch(*else_bb, &mut bb_patches);
                            }
                        } else {
                            let to_then = self.words.len();
                            self.emit(0x5400_0000 | u32::from(ccode), format_args!("b.{cname} 1f"));
                            self.emit_edge_moves(else_args, &func.block(*else_bb).params, &slots, saved_bytes, &mut pending);
                            self.emit_block_branch(*else_bb, &mut bb_patches);
                            let d = (self.words.len() as i64 - to_then as i64) as u32;
                            self.words[to_then] |= (d & 0x7FFFF) << 5;
                            self.emit_edge_moves(then_args, &func.block(*then_bb).params, &slots, saved_bytes, &mut pending);
                            if next_bb != Some(*then_bb) {
                                self.emit_block_branch(*then_bb, &mut bb_patches);
                            }
                        }
                    } else {
                        let cr = self.load_value(*cond, &slots, 10, saved_bytes);
                        if else_args.is_empty() {
                            self.emit(0xB500_0040 | u32::from(cr), format_args!("cbnz x{cr}, .+8"));
                            self.emit_block_branch(*else_bb, &mut bb_patches);
                            self.emit_edge_moves(then_args, &func.block(*then_bb).params, &slots, saved_bytes, &mut pending);
                            if next_bb != Some(*then_bb) {
                                self.emit_block_branch(*then_bb, &mut bb_patches);
                            }
                        } else {
                            self.emit(0xB400_0040 | u32::from(cr), format_args!("cbz x{cr}, .+8"));
                            let then_branch = self.words.len();
                            self.emit(0x1400_0000, "b 1f");
                            self.emit_edge_moves(else_args, &func.block(*else_bb).params, &slots, saved_bytes, &mut pending);
                            self.emit_block_branch(*else_bb, &mut bb_patches);
                            self.patch_block_branch(then_branch, self.words.len())?;
                            if let Some(listing) = &mut self.listing {
                                listing.push_str("  1:\n");
                            }
                            self.emit_edge_moves(then_args, &func.block(*then_bb).params, &slots, saved_bytes, &mut pending);
                            if next_bb != Some(*then_bb) {
                                self.emit_block_branch(*then_bb, &mut bb_patches);
                            }
                        }
                    }
                }
                Terminator::Switch { scrutinee, cases, default } => {
                    let sr = self.load_value(*scrutinee, &slots, 10, saved_bytes);
                    for (val, target_bb, target_args) in cases {
                        if *val < 4096 {
                            self.emit_cmp_imm(sr, *val as u32, false);
                        } else {
                            self.emit_mov_imm64(9, *val as u64);
                            self.emit_cmp(sr, 9);
                        }
                        let ne_skip = self.words.len();
                        self.emit(0x5400_0001, "b.ne .next_case");
                        self.emit_edge_moves(
                            target_args, &func.block(*target_bb).params, &slots, saved_bytes, &mut pending,
                        );
                        self.emit_block_branch(*target_bb, &mut bb_patches);
                        let next_w = self.words.len();
                        let d = (next_w as i64 - ne_skip as i64) as u32;
                        self.words[ne_skip] = 0x5400_0001 | ((d & 0x7FFFF) << 5);
                    }
                    self.emit_edge_moves(
                        &default.1, &func.block(default.0).params, &slots, saved_bytes, &mut pending,
                    );
                    if next_bb != Some(default.0) {
                        self.emit_block_branch(default.0, &mut bb_patches);
                    }
                }
                Terminator::Raise(v) if self.has_runtime => {
                    let er = self.load_value(*v, &slots, 10, saved_bytes);
                    self.emit_mov_rr(0, er);
                    self.emit_bl_trampoline(self.trampolines.raise);
                }
                Terminator::TailCallDirect { func: target_f, args, .. } => {
                    if use_shadow_frame {
                        self.emit_runtime_call(RuntimeHelper::ShadowPop);
                    }
                    self.emit_call_args(&operands, &mut pending, None, args, true);
                    let widx = self.words.len();
                    self.emit(0x1400_0000, format_args!("b f{} // tailcall", target_f.0));
                    call_patches.push((widx, *target_f, DirectRelocKind::Jump));
                }
                Terminator::TailCallIndirect { callee, args, .. } => {
                    if use_shadow_frame {
                        self.emit_runtime_call(RuntimeHelper::ShadowPop);
                    }
                    self.emit_call_args(&operands, &mut pending, Some(*callee), args, true);
                    self.emit_ldr_offset(16, 0, 16);
                    self.emit(0xD61F_0200, "br x16 // tailcall indirect");
                }
                Terminator::Unreachable => self.emit_trap(),
                term if static_executable || self.has_runtime => {
                    return Err(format!("unsupported AArch64 terminator {term:?} in `{}`", func.name));
                }
                _ => {
                    self.emit_trap();
                }
            }
            if let Some(locations) = &mut self.locations {
                let term_end = self.words.len() * 4;
                if let Some(origin) = bb.term.tail_origin() {
                    locations.record(term_start, term_end, origin);
                }
                visit_term_operands(&bb.term, |u| {
                    val_end_pc.entry(u).and_modify(|e| *e = (*e).max(term_end)).or_insert(term_end);
                });
            }
        }

        if let Some(locations) = &mut self.locations {
            let func_end = self.words.len() * 4;
            let param_set: HashSet<ValueId> = func.params.iter().map(|(v, _)| *v).collect();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if param_set.contains(&inst.result) || matches!(inst.ty, Type::Unit | Type::Never) {
                        continue;
                    }
                    if let Some(&l) = slots.get(&inst.result) {
                        let dloc = frame.debug_loc(l);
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

        // Patch intra-function branches
        for (widx, target_bb, cond) in bb_patches {
            let &target = bb_words.get(&target_bb)
                .ok_or_else(|| format!("missing AArch64 target block {} in `{}`", target_bb.0, func.name))?;
            match cond {
                None => self.patch_block_branch(widx, target)?,
                Some(_) => self.patch_block_bcond(widx, target)?,
            }
        }

        // Emit trailing GC shadow-frame liveness bitmaps (8-byte aligned) and patch ADR references.
        if let Some(maps) = shadow_maps {
            if !self.words.len().is_multiple_of(2) {
                self.emit(0xD503_201F, "nop");
            }
            let base_byte = self.words.len() * 4;
            let bytes_per_mask = ra.gc_shadow_count.div_ceil(64) * 8;
            for mask in maps.masks {
                for word in mask {
                    self.words.push(word as u32);
                    self.words.push((word >> 32) as u32);
                }
            }
            for (adr_widx, id) in shadow_patches {
                let target_byte = base_byte + id * bytes_per_mask;
                let delta = target_byte as i64 - (adr_widx * 4) as i64;
                if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                    return Err(format!("AArch64 shadow bitmap ADR out of range in `{}`", func.name));
                }
                let d = delta as u32;
                self.words[adr_widx] = 0x1000_0009 | ((d & 0x3) << 29) | (((d >> 2) & 0x7FFFF) << 5);
            }
        }
        Ok(())
    }

    fn emit_scalar(&mut self, op: ScalarOp, dst: u8, a: u8, b: u8, c: u8) {
        match op {
            ScalarOp::IntAlu(word, name, normalize) => {
                if b == 31 {
                    // NEG and MVN encode XZR in Rn, with the operand in Rm.
                    self.emit(word | (u32::from(a) << 16) | (31 << 5) | u32::from(dst),
                        format_args!("{name} x{dst}, x{a}"));
                } else {
                    self.emit_xrr(word, name, dst, a, b);
                }
                if let Some(w) = normalize {
                    self.emit_extend(dst, dst, w);
                }
            }
            ScalarOp::IntDiv(w, rem) => self.emit_div(w, rem, dst, a, b),
            ScalarOp::Shift(w, left) => {
                // A64 variable shifts reduce modulo the *register* width; Flisp traps
                // instead when the U32 count is outside the *value* width.
                self.emit_cmp_imm(b, w.bits(), false);
                let ok_branch = self.words.len();
                self.emit(0x5400_0003, "b.lo .shift_ok");
                self.emit_trap_call(NativeTrapCode::ShiftOutOfRange, b, None);
                let ok_target = self.words.len();
                self.words[ok_branch] = 0x5400_0003 | ((((ok_target - ok_branch) as u32) & 0x7FFFF) << 5);
                let (word, name) = if left {
                    (0x9AC0_2000, "lsl")
                } else if w.is_signed() {
                    (0x9AC0_2800, "asr")
                } else {
                    (0x9AC0_2400, "lsr")
                };
                self.emit_xrr(word, name, dst, a, b);
                if left {
                    self.emit_extend(dst, dst, w);
                }
            }
            ScalarOp::IntCast(src, target) => {
                if src.bits() <= target.bits() && src.is_signed() == target.is_signed()
                    || src.bits() < target.bits() && !src.is_signed()
                {
                    // Already canonical at the destination width.
                    self.emit_mov_rr(dst, a);
                } else {
                    self.emit_extend(dst, a, target);
                }
            }
            ScalarOp::Compare(fp, cond, name) => {
                if let Some(w) = fp {
                    let (fmt, fp, _) = fp_format(w);
                    self.emit_fp_mov(w, true, a, 0);
                    self.emit_fp_mov(w, true, b, 1);
                    self.emit(0x1E21_2000 | fmt, format_args!("fcmp {fp}0, {fp}1"));
                } else {
                    self.emit_cmp(a, b);
                }
                let inv = u32::from(cond ^ 1);
                self.emit(0x9A9F_07E0 | (inv << 12) | u32::from(dst), format_args!("cset x{dst}, {name}"));
            }
            ScalarOp::BoolNot => {
                self.emit(0xD240_0000 | (u32::from(a) << 5) | u32::from(dst),
                    format_args!("eor x{dst}, x{a}, #1"));
            }
            ScalarOp::Bits => self.emit_mov_rr(dst, a),
            ScalarOp::FloatAlu(w, word, name) => {
                let (fmt, fp, _) = fp_format(w);
                self.emit_fp_mov(w, true, a, 0);
                if b == 31 {
                    self.emit(word | fmt, format_args!("{name} {fp}0, {fp}0"));
                } else {
                    self.emit_fp_mov(w, true, b, 1);
                    self.emit(word | fmt | (1 << 16), format_args!("{name} {fp}0, {fp}0, {fp}1"));
                }
                self.emit_fp_mov(w, false, dst, 0);
            }
            ScalarOp::FloatMinMax(w, min) => {
                let (fmt, fp, _) = fp_format(w);
                self.emit_fp_mov(w, true, a, 0);
                self.emit_fp_mov(w, true, b, 1);
                // Replace a lone NaN (including a signaling NaN) with the numeric operand.
                // Ordinary FMIN/FMAX then get the signed-zero rule right in either order.
                self.emit(0x1E20_2000 | fmt, format_args!("fcmp {fp}0, {fp}0"));
                self.emit(0x1E20_6C20 | fmt, format_args!("fcsel {fp}0, {fp}1, {fp}0, vs"));
                self.emit(0x1E21_2020 | fmt, format_args!("fcmp {fp}1, {fp}1"));
                self.emit(0x1E21_6C01 | fmt, format_args!("fcsel {fp}1, {fp}0, {fp}1, vs"));
                let (word, name) = if min { (0x1E21_5800, "fmin") } else { (0x1E21_4800, "fmax") };
                self.emit(word | fmt, format_args!("{name} {fp}0, {fp}0, {fp}1"));
                self.emit_fp_mov(w, false, dst, 0);
            }
            ScalarOp::FloatFma(w) => {
                let (fmt, fp, _) = fp_format(w);
                self.emit_fp_mov(w, true, a, 0);
                self.emit_fp_mov(w, true, b, 1);
                self.emit_fp_mov(w, true, c, 2);
                self.emit(0x1F01_0800 | fmt, format_args!("fmadd {fp}0, {fp}0, {fp}1, {fp}2"));
                self.emit_fp_mov(w, false, dst, 0);
            }
            ScalarOp::FloatCast(src, target) => {
                if src == target {
                    self.emit_mov_rr(dst, a);
                } else {
                    self.emit_fp_mov(src, true, a, 0);
                    if target == FloatWidth::F32 {
                        self.emit(0x1E62_4000, "fcvt s0, d0");
                    } else {
                        self.emit(0x1E22_C000, "fcvt d0, s0");
                    }
                    self.emit_fp_mov(target, false, dst, 0);
                }
            }
            ScalarOp::IntToFloat(src, target) => {
                let (fmt, fp, _) = fp_format(target);
                let (word, name) = if src.is_signed() { (0x9E22_0000, "scvtf") } else { (0x9E23_0000, "ucvtf") };
                self.emit(word | fmt | (u32::from(a) << 5), format_args!("{name} {fp}0, x{a}"));
                self.emit_fp_mov(target, false, dst, 0);
            }
            ScalarOp::FloatToInt(src, target) => self.emit_float_to_int(src, target, dst, a),
            ScalarOp::Clz(w) => {
                // Zero-extend narrow values, compute 64-bit CLZ, subtract (64 - bits).
                self.emit_extend(9, a, IntWidth::U64);
                let mask = u64::MAX >> (64 - w.bits());
                if w.bits() < 64 {
                    self.emit_mov_imm64(10, mask);
                    self.emit_xrr(0x8A00_0000, "and", 9, 9, 10);
                }
                self.emit(0xDAC0_1000 | (9 << 5) | u32::from(dst), format_args!("clz x{dst}, x9"));
                let adj = 64 - w.bits();
                if adj > 0 {
                    self.emit(0xD100_0000 | (adj << 10) | (u32::from(dst) << 5) | u32::from(dst),
                        format_args!("sub x{dst}, x{dst}, #{adj}"));
                }
            }
            ScalarOp::Popcnt(w) => {
                if w.bits() < 64 {
                    let mask = u64::MAX >> (64 - w.bits());
                    self.emit_mov_imm64(16, mask);
                    self.emit_xrr(0x8A00_0000, "and", 9, a, 16);
                } else {
                    self.emit_mov_rr(9, a);
                }
                self.emit(0x9E67_0000 | (9 << 5), "fmov d0, x9");
                self.emit(0x0E20_5800, "cnt v0.8b, v0.8b");
                self.emit(0x0E31_B800, "addv b0, v0.8b");
                self.emit(0x0E01_3C00 | u32::from(dst), format_args!("umov w{dst}, v0.b[0]"));
            }
            ScalarOp::SatAdd(w) | ScalarOp::SatSub(w) => {
                let is_add = matches!(op, ScalarOp::SatAdd(_));
                if w.bits() == 64 {
                    let word = if is_add { 0xAB00_0000 } else { 0xEB00_0000 };
                    let name = if is_add { "adds" } else { "subs" };
                    self.emit_xrr(word, name, dst, a, b);
                    if !w.is_signed() {
                        if is_add {
                            self.emit_mov_imm64(9, u64::MAX);
                            // csel x{dst}, x9, x{dst}, hs (C==1 means unsigned add overflow)
                            self.emit(
                                0x9A80_2000 | (u32::from(dst) << 16) | (9 << 5) | u32::from(dst),
                                format_args!("csel x{dst}, x9, x{dst}, hs"),
                            );
                        } else {
                            // csel x{dst}, x{dst}, xzr, hs (C==1 means no borrow)
                            self.emit(
                                0x9A9F_2000 | (u32::from(dst) << 5) | u32::from(dst),
                                format_args!("csel x{dst}, x{dst}, xzr, hs"),
                            );
                        }
                    } else {
                        // Signed overflow (V==1): sign-fill x9 = dst >> 63, flip bit 63 -> MAX if wrapped neg else MIN.
                        self.emit(0x937F_FC00 | (u32::from(dst) << 5) | 9, format_args!("asr x9, x{dst}, #63"));
                        self.emit_mov_imm64(16, 0x8000_0000_0000_0000u64);
                        self.emit_xrr(0xCA00_0000, "eor", 9, 9, 16);
                        // csel x{dst}, x9, x{dst}, vs (cond = 6)
                        self.emit(
                            0x9A80_6000 | (u32::from(dst) << 16) | (9 << 5) | u32::from(dst),
                            format_args!("csel x{dst}, x9, x{dst}, vs"),
                        );
                    }
                } else {
                    let word = if is_add { 0x8B00_0000 } else { 0xCB00_0000 };
                    let name = if is_add { "add" } else { "sub" };
                    self.emit_xrr(word, name, dst, a, b);
                    let (min_v, max_v) = if !w.is_signed() {
                        (0u64, u64::MAX >> (64 - w.bits()))
                    } else {
                        ((i64::MIN >> (64 - w.bits())) as u64, (i64::MAX >> (64 - w.bits())) as u64)
                    };
                    self.emit_mov_imm64(9, max_v);
                    self.emit_cmp(dst, 9);
                    self.emit(
                        0x9A80_C000 | (u32::from(dst) << 16) | (9 << 5) | u32::from(dst),
                        format_args!("csel x{dst}, x9, x{dst}, gt"),
                    );
                    self.emit_mov_imm64(9, min_v);
                    self.emit_cmp(dst, 9);
                    self.emit(
                        0x9A80_B000 | (u32::from(dst) << 16) | (9 << 5) | u32::from(dst),
                        format_args!("csel x{dst}, x9, x{dst}, lt"),
                    );
                    self.emit_extend(dst, dst, w);
                }
            }
            ScalarOp::SatMul(w) => {
                if w.bits() == 64 {
                    if !w.is_signed() {
                        self.emit_xrr(0x9B00_7C00, "mul", 9, a, b);
                        self.emit_xrr(0x9BC0_7C00, "umulh", 16, a, b);
                        self.emit(0xF100_021F, "cmp x16, #0");
                        self.emit_mov_imm64(17, u64::MAX);
                        // csel x{dst}, x9, x17, eq (cond=0)
                        self.emit(
                            0x9A91_0120 | u32::from(dst),
                            format_args!("csel x{dst}, x9, x17, eq"),
                        );
                    } else {
                        // Use only non-allocatable scratch registers x9, x16, x17 (preserving a/b/x12..x15).
                        self.emit_xrr(0x9B00_7C00, "mul", 9, a, b);
                        self.emit_xrr(0x9B40_7C00, "smulh", 16, a, b);
                        self.emit_xrr(0xCA00_0000, "eor", 17, a, b);
                        // subs xzr, x16, x9, asr #63
                        self.emit(0xEB89_FE1F, "cmp x16, x9, asr #63");
                        self.emit(0x937F_FC00 | (17 << 5) | 17, "asr x17, x17, #63");
                        self.emit_mov_imm64(16, i64::MAX as u64);
                        self.emit_xrr(0xCA00_0000, "eor", 17, 17, 16);
                        // csel x{dst}, x9, x17, eq (cond=0)
                        self.emit(
                            0x9A91_0120 | u32::from(dst),
                            format_args!("csel x{dst}, x9, x17, eq"),
                        );
                    }
                } else {
                    self.emit_xrr(0x9B00_7C00, "mul", dst, a, b);
                    if !w.is_signed() {
                        let max_v = u64::MAX >> (64 - w.bits());
                        self.emit_mov_imm64(9, max_v);
                        self.emit_cmp(dst, 9);
                        self.emit(
                            0x9A80_8000 | (u32::from(dst) << 16) | (9 << 5) | u32::from(dst),
                            format_args!("csel x{dst}, x9, x{dst}, hi"),
                        );
                    } else {
                        let max_v = (i64::MAX >> (64 - w.bits())) as u64;
                        let min_v = (i64::MIN >> (64 - w.bits())) as u64;
                        self.emit_mov_imm64(9, max_v);
                        self.emit_cmp(dst, 9);
                        self.emit(
                            0x9A80_C000 | (u32::from(dst) << 16) | (9 << 5) | u32::from(dst),
                            format_args!("csel x{dst}, x9, x{dst}, gt"),
                        );
                        self.emit_mov_imm64(9, min_v);
                        self.emit_cmp(dst, 9);
                        self.emit(
                            0x9A80_B000 | (u32::from(dst) << 16) | (9 << 5) | u32::from(dst),
                            format_args!("csel x{dst}, x9, x{dst}, lt"),
                        );
                    }
                    self.emit_extend(dst, dst, w);
                }
            }
            ScalarOp::Ctz(w) => {
                // rbit x9, xa; clz xdst, x9; clamp to w.bits()
                self.emit(0xDAC0_0000 | (u32::from(a) << 5) | 9, format_args!("rbit x9, x{a}"));
                self.emit(0xDAC0_1000 | (9 << 5) | u32::from(dst), format_args!("clz x{dst}, x9"));
                if w.bits() < 64 {
                    self.emit_mov_imm64(9, u64::from(w.bits()));
                    self.emit_cmp(dst, 9);
                    self.emit(0x9A89_9000 | (u32::from(dst) << 5) | u32::from(dst),
                        format_args!("csel x{dst}, x{dst}, x9, ls"));
                }
            }
            ScalarOp::Rot(w, left) => {
                let bits = w.bits();
                self.emit_mov_imm64(9, u64::from(bits - 1));
                self.emit_xrr(0x8A00_0000, "and", 9, b, 9); // count = b & (bits-1)
                if bits == 64 {
                    if left {
                        self.emit(0xCB09_03E9, "neg x9, x9");
                    }
                    self.emit_xrr(0x9AC0_2C00, "ror", dst, a, 9);
                } else {
                    // Use x16/x17 so spilled a (x10) and b (x11) are never clobbered.
                    self.emit_mov_imm64(16, u64::MAX >> (64 - bits));
                    self.emit_xrr(0x8A00_0000, "and", 16, a, 16); // masked a
                    self.emit_mov_imm64(17, u64::from(bits));
                    self.emit_xrr(0xCB00_0000, "sub", 17, 17, 9); // bits - count
                    let (op1, op2) = if left { (0x9AC0_2000, 0x9AC0_2400) } else { (0x9AC0_2400, 0x9AC0_2000) };
                    self.emit_xrr(op1, "shift1", dst, 16, 9);
                    self.emit_xrr(op2, "shift2", 9, 16, 17);
                    self.emit_xrr(0xAA00_0000, "orr", dst, dst, 9);
                    self.emit_extend(dst, dst, w);
                }
            }
            ScalarOp::CharToU32 => self.emit_mov_rr(dst, a),
            ScalarOp::U32ToChar => {
                // Validate Unicode scalar value: <= 0x10_FFFF and not surrogate 0xD800..=0xDFFF.
                self.emit_extend(dst, a, IntWidth::U32);
                self.emit_mov_imm64(9, 0x10_FFFF);
                self.emit_cmp(dst, 9);
                let too_big = self.words.len();
                self.emit(0x5400_0008, "b.hi .bad_char");
                self.emit_mov_imm64(9, 0xD800);
                self.emit_xrr(0xCB00_0000, "sub", 16, dst, 9);
                self.emit_mov_imm64(9, 0x800);
                self.emit_cmp(16, 9);
                let ok_char = self.words.len();
                self.emit(0x5400_0002, "b.hs .ok_char");
                let bad_w = self.words.len();
                let d1 = (bad_w as i64 - too_big as i64) as u32;
                self.words[too_big] = 0x5400_0008 | ((d1 & 0x7FFFF) << 5);
                self.emit_trap_call(NativeTrapCode::InvalidUnicodeScalar, dst, None);
                let ok_w = self.words.len();
                let d2 = (ok_w as i64 - ok_char as i64) as u32;
                self.words[ok_char] = 0x5400_0002 | ((d2 & 0x7FFFF) << 5);
            }
            ScalarOp::HeapLen => self.emit_ldr_offset(dst, a, 8),
            ScalarOp::CellGet => self.emit_ldr_offset(dst, a, 8),
            ScalarOp::StrByteAt => {
                // Bounds check: index b < [a + 8] (byte_len) unsigned; trap on out-of-bounds.
                self.emit_ldr_offset(9, a, 8);
                self.emit_cmp(b, 9);
                let ok_j = self.words.len();
                self.emit(0x5400_0003, "b.lo .str_byte_ok");
                self.emit_trap_call(NativeTrapCode::BoundsOutOfRange, b, Some(9));
                let ok_w = self.words.len();
                let d = (ok_w as i64 - ok_j as i64) as u32;
                self.words[ok_j] = 0x5400_0003 | ((d & 0x7FFFF) << 5);
                self.emit_add_imm(9, a, 16);
                let word = 0x3860_6800 | (u32::from(b) << 16) | (9 << 5) | u32::from(dst);
                self.emit(word, format_args!("ldrb w{dst}, [x9, x{b}]"));
            }
        }
    }

    fn emit_xrr(&mut self, word: u32, name: &str, dst: u8, a: u8, b: u8) {
        self.emit(word | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(dst),
            format_args!("{name} x{dst}, x{a}, x{b}"));
    }

    /// Every narrow integer held in an X register is sign- or zero-extended.
    fn emit_extend(&mut self, dst: u8, src: u8, width: IntWidth) {
        let bits = width.bits();
        if bits == 64 {
            self.emit_mov_rr(dst, src);
        } else {
            let (word, name) = if width.is_signed() { (0x9340_0000, "sbfm") } else { (0xD340_0000, "ubfm") };
            let top = bits - 1;
            self.emit(word | (top << 10) | (u32::from(src) << 5) | u32::from(dst),
                format_args!("{name} x{dst}, x{src}, #0, #{top}"));
        }
    }

    fn emit_cmp(&mut self, a: u8, b: u8) {
        self.emit(0xEB00_001F | (u32::from(b) << 16) | (u32::from(a) << 5),
            format_args!("cmp x{a}, x{b}"));
    }

    fn emit_cmp_imm(&mut self, src: u8, imm: u32, negative: bool) {
        let (word, name) = if negative { (0xB100_001F, "cmn") } else { (0xF100_001F, "cmp") };
        self.emit(word | (imm << 10) | (u32::from(src) << 5), format_args!("{name} x{src}, #{imm}"));
    }

    fn emit_trap(&mut self) {
        self.emit(0xD420_0000, "brk #0");
    }

    fn emit_div(&mut self, w: IntWidth, rem: bool, dst: u8, a: u8, b: u8) {
        // Hardware division returns zero for a zero divisor and does not trap on MIN/-1.
        let nz_branch = self.words.len();
        self.emit(0xB500_0000 | u32::from(b), format_args!("cbnz x{b}, .div_nz"));
        self.emit_trap_call(NativeTrapCode::DivByZero, 0, None);
        let nz_target = self.words.len();
        self.words[nz_branch] =
            0xB500_0000 | ((((nz_target - nz_branch) as u32) & 0x7FFFF) << 5) | u32::from(b);
        let (word, name) = if w.is_signed() {
            self.emit_cmp_imm(b, 1, true);
            let not_neg1 = self.words.len();
            self.emit(0x5400_0001, "b.ne .div_ok");
            // Encode the signed minimum as an ORR logical immediate: a run of
            // (65 - bits) ones rotated right by the same number of positions.
            let top_ones = 65 - w.bits();
            let minimum = u64::MAX << (w.bits() - 1);
            self.emit(0xB240_03E9 | (top_ones << 16) | ((top_ones - 1) << 10),
                format_args!("orr x9, xzr, #{minimum:#x}"));
            self.emit_cmp(a, 9);
            let not_min = self.words.len();
            self.emit(0x5400_0001, "b.ne .div_ok");
            self.emit_trap_call(NativeTrapCode::SignedOverflow, 0, None);
            let ok_target = self.words.len();
            self.words[not_neg1] = 0x5400_0001 | ((((ok_target - not_neg1) as u32) & 0x7FFFF) << 5);
            self.words[not_min] = 0x5400_0001 | ((((ok_target - not_min) as u32) & 0x7FFFF) << 5);
            (0x9AC0_0C00, "sdiv")
        } else {
            (0x9AC0_0800, "udiv")
        };
        self.emit_xrr(word, name, if rem { 9 } else { dst }, a, b);
        if rem {
            self.emit(0x9B00_8000 | (u32::from(b) << 16) | (u32::from(a) << 10) | (9 << 5) | u32::from(dst),
                format_args!("msub x{dst}, x9, x{b}, x{a}"));
        }
    }

    fn emit_fp_mov(&mut self, w: FloatWidth, into_fp: bool, gp: u8, fp: u8) {
        let (fmt, float, int) = fp_format(w);
        let sf = if w == FloatWidth::F64 { 1 << 31 } else { 0 };
        if into_fp {
            self.emit(0x1E27_0000 | sf | fmt | (u32::from(gp) << 5) | u32::from(fp),
                format_args!("fmov {float}{fp}, {int}{gp}"));
        } else {
            self.emit(0x1E26_0000 | sf | fmt | (u32::from(fp) << 5) | u32::from(gp),
                format_args!("fmov {int}{gp}, {float}{fp}"));
        }
    }

    fn emit_float_to_int(&mut self, src: FloatWidth, target: IntWidth, dst: u8, a: u8) {
        let (fmt, fp, _) = fp_format(src);
        self.emit_fp_mov(src, true, a, 0);
        let signed = target.is_signed();
        let (word, name) = if signed { (0x9E38_0000, "fcvtzs") } else { (0x9E39_0000, "fcvtzu") };
        self.emit(word | fmt | u32::from(dst), format_args!("{name} x{dst}, {fp}0"));
        // FCVTZ{S,U} already maps NaN to zero and saturates at X-register limits.
        // Clamp to the actual destination range rather than truncating narrow results.
        let bits = target.bits();
        if bits < 64 {
            let max = u64::MAX >> (64 - bits + u32::from(signed));
            self.emit_mov_imm64(9, max);
            self.emit_cmp(dst, 9);
            let (cond, name) = if signed { (13, "le") } else { (9, "ls") };
            self.emit(0x9A89_0000 | (cond << 12) | (u32::from(dst) << 5) | u32::from(dst),
                format_args!("csel x{dst}, x{dst}, x9, {name}"));
            if signed {
                self.emit_mov_imm64(9, (i64::MIN >> (64 - bits)) as u64);
                self.emit_cmp(dst, 9);
                self.emit(0x9A89_A000 | (u32::from(dst) << 5) | u32::from(dst),
                    format_args!("csel x{dst}, x{dst}, x9, ge"));
            }
        }
    }

    fn emit_block_branch(&mut self, target: BlockId, patches: &mut Vec<(usize, BlockId, Option<u8>)>) {
        patches.push((self.words.len(), target, None));
        self.emit(0x1400_0000, format_args!("b .bb{}", target.0));
    }

    fn emit_block_bcond(
        &mut self,
        cond: u8,
        name: &str,
        target: BlockId,
        patches: &mut Vec<(usize, BlockId, Option<u8>)>,
    ) {
        patches.push((self.words.len(), target, Some(cond)));
        self.emit(0x5400_0000 | u32::from(cond), format_args!("b.{name} .bb{}", target.0));
    }

    fn patch_block_branch(&mut self, branch: usize, target: usize) -> Result<(), String> {
        let delta = target as i64 - branch as i64;
        if !(-(1 << 25)..(1 << 25)).contains(&delta) {
            return Err(format!("AArch64 block branch out of range at byte {}", branch * 4));
        }
        self.words[branch] |= (delta as u32) & 0x03FF_FFFF;
        Ok(())
    }

    fn patch_block_bcond(&mut self, branch: usize, target: usize) -> Result<(), String> {
        let delta = target as i64 - branch as i64;
        if !(-(1 << 18)..(1 << 18)).contains(&delta) {
            return Err(format!("AArch64 conditional branch out of range at byte {}", branch * 4));
        }
        self.words[branch] |= ((delta as u32) & 0x7FFFF) << 5;
        Ok(())
    }

    fn emit_shadow_map(
        &mut self,
        shadow_base: u32,
        id: usize,
        mask: &[u64],
        patches: &mut Vec<(usize, usize)>,
    ) {
        patches.push((self.words.len(), id));
        self.emit(0x1000_0009, format_args!("adr x9, .shadow_map_{id}"));
        self.emit_stack(false, 9, shadow_base + std::mem::offset_of!(GcShadowFrame, live) as u32);
        let base = shadow_base + std::mem::size_of::<GcShadowFrame>() as u32;
        let mut live_slots = Vec::new();
        for (i, &word) in mask.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                live_slots.push((base + ((i * 64 + bits.trailing_zeros() as usize) * 8) as u32) as i32);
                bits &= bits - 1;
            }
        }
        self.stack_maps.push(StackMapEntry {
            pc_offset: (self.words.len() * 4) as u32,
            live_ref_slots: live_slots,
            live_ref_regs: Vec::new(),
        });
    }

    fn pair_reg(loc: Location, fallback: u8) -> u8 {
        match loc {
            Location::Reg(reg) => reg,
            Location::StackSlot(_) => fallback,
        }
    }

    fn direct_arity(&self, args: &[ValueId], types: &HashMap<ValueId, Type>) -> usize {
        if self.has_runtime {
            args.len()
        } else {
            args.len() + args.iter().filter(|&&arg| matches!(types[&arg], Type::Slice(_) | Type::ReadSlice(_))).count()
        }
    }

    fn emit_call_args(
        &mut self,
        operands: &A64Operands<'_>,
        pending: &mut Vec<(Location, Location)>,
        callee: Option<ValueId>,
        args: &[ValueId],
        tail: bool,
    ) {
        let frame = operands.frame;
        let arity = if callee.is_some() { args.len() + 1 } else { self.direct_arity(args, operands.types) };
        let outgoing = stack_arg_bytes(arity);
        let (saved_bytes, stack_start) = if tail {
            if frame.record && outgoing > frame.incoming {
                self.emit(0xA940_7BBD, "ldp x29, x30, [x29]");
            }
            (frame.saved_bytes(), frame.arg_base() + frame.incoming - outgoing)
        } else {
            self.emit_adjust_sp(outgoing, false);
            (frame.saved_bytes() + outgoing, 0)
        };
        let split_slices = callee.is_none() && !self.has_runtime;
        let mut fields = [0u32; ARG_REGS.len()];
        let mut word = 0;
        let mut assign = |src: Location, field: u32| {
            if let Some(&reg) = ARG_REGS.get(word) {
                let dst = Location::Reg(reg);
                if src != dst {
                    pending.push((src, dst));
                }
                fields[word] = field;
            } else {
                let reg = self.load_location(src, 10, saved_bytes);
                let value = if field != 0 {
                    self.emit_ldr_offset(10, reg, field);
                    10
                } else {
                    reg
                };
                self.emit_stack(false, value, stack_start + (word - ARG_REGS.len()) as u32 * 8);
            }
            word += 1;
        };
        for &arg in callee.iter().chain(args) {
            let src = operands.slots[&arg];
            if split_slices && matches!(operands.types[&arg], Type::Slice(_) | Type::ReadSlice(_)) {
                if let Some(&len) = operands.slice_lengths.get(&arg) {
                    assign(src, 0);
                    assign(len, 0);
                } else {
                    assign(src, 16);
                    assign(src, 8);
                }
            } else {
                assign(src, 0);
            }
        }
        schedule_moves(pending, Location::Reg(11), |dst, src| self.emit_move(dst, src, saved_bytes));
        if split_slices {
            for (reg, field) in ARG_REGS.into_iter().zip(fields).take(word) {
                if field != 0 {
                    self.emit_ldr_offset(reg, reg, field);
                }
            }
        }
        if tail {
            self.emit_epilogue(frame, outgoing);
        }
    }

    fn emit_runtime_pair(&mut self, first: u8, dst: u8, second: u8) {
        if second == 0 && first != 0 {
            if first == dst {
                self.emit_mov_rr(17, first);
                self.emit_mov_rr(dst, 0);
                self.emit_mov_rr(0, 17);
            } else {
                self.emit_mov_rr(dst, 0);
                self.emit_mov_rr(0, first);
            }
        } else {
            self.emit_mov_rr(0, first);
            self.emit_mov_rr(dst, second);
        }
    }

    fn emit_edge_moves(
        &mut self,
        args: &[ValueId],
        params: &[(ValueId, Type)],
        slots: &HashMap<ValueId, Location>,
        saved_bytes: u32,
        pending: &mut Vec<(Location, Location)>,
    ) {
        pending.extend(args.iter().zip(params).filter_map(|(arg, (param, _))| {
            let src = slots.get(arg).copied().unwrap_or(Location::Reg(9));
            let dst = *slots.get(param)?;
            Some((src, dst))
        }));
        schedule_moves(pending, Location::Reg(11), |dst, src| self.emit_move(dst, src, saved_bytes));
    }

    fn emit_move(&mut self, dst: Location, src: Location, saved_bytes: u32) {
        let from = self.load_location(src, Self::result_reg(dst), saved_bytes);
        match dst {
            Location::Reg(reg) => self.emit_mov_rr(reg, from),
            Location::StackSlot(_) => self.store_result(dst, from, saved_bytes),
        }
    }

    fn result_reg(loc: Location) -> u8 {
        match loc {
            Location::Reg(reg) => reg,
            Location::StackSlot(_) => 10,
        }
    }

    fn load_value(&mut self, value: ValueId, slots: &HashMap<ValueId, Location>, scratch: u8, saved_bytes: u32) -> u8 {
        self.load_location(slots.get(&value).copied().unwrap_or(Location::Reg(9)), scratch, saved_bytes)
    }

    fn load_location(&mut self, loc: Location, scratch: u8, saved_bytes: u32) -> u8 {
        match loc {
            Location::Reg(reg) => reg,
            Location::StackSlot(offset) => {
                self.emit_stack(true, scratch, saved_bytes + offset.unsigned_abs() - 8);
                scratch
            }
        }
    }

    fn store_result(&mut self, loc: Location, reg: u8, saved_bytes: u32) {
        if let Location::StackSlot(offset) = loc {
            self.emit_stack(false, reg, saved_bytes + offset.unsigned_abs() - 8);
        }
    }

    fn emit(&mut self, word: u32, asm: impl Display) {
        self.words.push(word);
        if let Some(listing) = &mut self.listing {
            writeln!(listing, "    {asm}").unwrap();
        }
    }

    fn emit_mov_rr(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        // ORR Xd, XZR, Xm
        let w = 0xAA00_03E0 | ((src as u32) << 16) | (dst as u32);
        self.emit(w, format_args!("mov x{dst}, x{src}"));
    }

    fn emit_mov_imm64(&mut self, dst: u8, imm: u64) {
        let lo = (imm & 0xFFFF) as u32;
        self.emit(0xD280_0000 | (lo << 5) | (dst as u32), format_args!("movz x{dst}, #{lo}"));
        for shift in [16u32, 32, 48] {
            let chunk = ((imm >> shift) & 0xFFFF) as u32;
            if chunk != 0 {
                let hw = shift / 16;
                let w = 0xF280_0000 | (hw << 21) | (chunk << 5) | (dst as u32);
                self.emit(w, format_args!("movk x{dst}, #{chunk}, lsl #{shift}"));
            }
        }
    }

    fn emit_global_access(&mut self, binding: BindingId, load: bool, reg: u8) -> usize {
        let offset = self.words.len() * 4;
        // ADR_PREL_PG_HI21 writes the page delta; LDST64_ABS_LO12_NC writes bits 11:3.
        self.emit(0x9000_0008, format_args!("adrp x8, global{}", binding.0));
        let (mnemonic, opcode) = if load { ("ldr", 0xF940_0000) } else { ("str", 0xF900_0000) };
        self.emit(opcode | (8 << 5) | u32::from(reg),
            format_args!("{mnemonic} x{reg}, [x8, :lo12:global{}]", binding.0));
        offset
    }

    fn emit_stack(&mut self, load: bool, reg: u8, bytes: u32) {
        let (mnemonic, opcode) = if load { ("ldr", 0xF940_0000) } else { ("str", 0xF900_0000) };
        // Scalar slots are 8-byte aligned; LDR/STR X scale their 12-bit immediate by eight.
        let slot = bytes / 8;
        if slot < 4096 {
            let word = opcode | (slot << 10) | (31 << 5) | u32::from(reg);
            self.emit(word, format_args!("{mnemonic} x{reg}, [sp, #{bytes}]"));
        } else {
            self.emit_mov_imm64(8, u64::from(bytes));
            // Register-offset form with UXTX (LSL #0) explicitly permits SP as the base.
            let opcode = if load { 0xF860_6800 } else { 0xF820_6800 };
            self.emit(opcode | (8 << 16) | (31 << 5) | u32::from(reg),
                format_args!("{mnemonic} x{reg}, [sp, x8]"));
        }
    }

    fn emit_saved_pair(&mut self, load: bool, off: u32, first: u8, second: Option<u8>) {
        if let Some(second) = second {
            let (name, opcode) = if load { ("ldp", 0xA940_03E0) } else { ("stp", 0xA900_03E0) };
            let word = opcode | (off / 8 << 15) | (u32::from(second) << 10) | u32::from(first);
            self.emit(word, format_args!("{name} x{first}, x{second}, [sp, #{off}]"));
        } else {
            self.emit_stack(load, first, off);
        }
    }

    fn emit_prologue(&mut self, frame: A64Frame) {
        let start = self.words.len();
        if frame.record {
            self.emit(0xA9BF_7BFD, "stp x29, x30, [sp, #-16]!");
            self.emit(0x9100_03FD, "mov x29, sp");
        }
        self.emit_adjust_sp(frame.bytes, false);
        let allocated = (self.words.len() - start) * 4;
        let mut saved = Vec::new();
        for (off, first, second) in frame.saved_pairs() {
            self.emit_saved_pair(false, off, first, second);
            if self.locations.is_some() {
                let pc = ((self.words.len() - start) * 4) as u8;
                let cfa = off as i32 - frame.arg_base() as i32;
                saved.push((pc, first, cfa));
                if let Some(reg) = second {
                    saved.push((pc, reg, cfa + 8));
                }
            }
        }
        if let Some(locations) = &mut self.locations {
            locations.set_frame_pointer(frame.record);
            locations.set_cfi(frame.bytes, if frame.record { 0 } else { allocated as u8 }, saved);
        }
    }

    fn emit_epilogue(&mut self, frame: A64Frame, outgoing: u32) {
        for (off, first, second) in frame.saved_pairs() {
            self.emit_saved_pair(true, off, first, second);
        }
        if frame.record && outgoing <= frame.incoming {
            self.emit_adjust_sp(frame.bytes, true);
            let pop = 16 + frame.incoming - outgoing;
            let post = pop.min(496);
            self.emit(0xA8C0_7BFD | (post / 8 << 15), format_args!("ldp x29, x30, [sp], #{post}"));
            self.emit_adjust_sp(pop - post, true);
        } else {
            self.emit_adjust_sp(frame.arg_base() + frame.incoming - outgoing, true);
        }
    }

    fn emit_adjust_sp(&mut self, bytes: u32, add: bool) {
        // ADD/SUB immediate supports imm12 and imm12 << 12. Each adjustment
        // keeps SP aligned, including for frames larger than a single imm12.
        let (opcode, name) = if add { (0x9100_03FF, "add") } else { (0xD100_03FF, "sub") };
        let mut pages = bytes >> 12;
        while pages != 0 {
            let chunk = pages.min(4095);
            self.emit(opcode | (1 << 22) | (chunk << 10), format_args!("{name} sp, sp, #{chunk}, lsl #12"));
            pages -= chunk;
        }
        let remainder = bytes & 4095;
        if remainder != 0 {
            self.emit(opcode | (remainder << 10), format_args!("{name} sp, sp, #{remainder}"));
        }
    }

    fn emit_add_sp_imm(&mut self, dst: u8, bytes: u32) {
        if bytes < 4096 {
            self.emit(0x9100_03E0 | (bytes << 10) | u32::from(dst), format_args!("add x{dst}, sp, #{bytes}"));
        } else {
            self.emit_mov_imm64(8, u64::from(bytes));
            self.emit(0x8B28_63E0 | u32::from(dst), format_args!("add x{dst}, sp, x8"));
        }
    }

    fn emit_add_imm(&mut self, dst: u8, src: u8, imm: u32) {
        if imm < 4096 {
            self.emit(
                0x9100_0000 | (imm << 10) | (u32::from(src) << 5) | u32::from(dst),
                format_args!("add x{dst}, x{src}, #{imm}"),
            );
        } else {
            self.emit_mov_imm64(8, u64::from(imm));
            self.emit_xrr(0x8B00_0000, "add", dst, src, 8);
        }
    }

    fn emit_ldr_offset(&mut self, dst: u8, base: u8, bytes: u32) {
        let slot = bytes / 8;
        if bytes.is_multiple_of(8) && slot < 4096 {
            self.emit(
                0xF940_0000 | (slot << 10) | (u32::from(base) << 5) | u32::from(dst),
                format_args!("ldr x{dst}, [x{base}, #{bytes}]"),
            );
        } else {
            self.emit_mov_imm64(8, u64::from(bytes));
            self.emit(
                0xF868_6800 | (u32::from(base) << 5) | u32::from(dst),
                format_args!("ldr x{dst}, [x{base}, x8]"),
            );
        }
    }

    fn emit_str_offset(&mut self, src: u8, base: u8, bytes: u32) {
        let slot = bytes / 8;
        if bytes.is_multiple_of(8) && slot < 4096 {
            self.emit(
                0xF900_0000 | (slot << 10) | (u32::from(base) << 5) | u32::from(src),
                format_args!("str x{src}, [x{base}, #{bytes}]"),
            );
        } else {
            self.emit_mov_imm64(8, u64::from(bytes));
            self.emit(
                0xF828_6800 | (u32::from(base) << 5) | u32::from(src),
                format_args!("str x{src}, [x{base}, x8]"),
            );
        }
    }

    fn emit_load_element(&mut self, dst: u8, base: u8, idx: u8, stride: u32, ty: &Type) {
        match stride {
            1 => {
                let w = 0x3860_6800 | (u32::from(idx) << 16) | (u32::from(base) << 5) | u32::from(dst);
                self.emit(w, format_args!("ldrb w{dst}, [x{base}, x{idx}]"));
            }
            2 => {
                let w = 0x7860_7800 | (u32::from(idx) << 16) | (u32::from(base) << 5) | u32::from(dst);
                self.emit(w, format_args!("ldrh w{dst}, [x{base}, x{idx}, lsl #1]"));
            }
            4 => {
                let w = 0xB860_7800 | (u32::from(idx) << 16) | (u32::from(base) << 5) | u32::from(dst);
                self.emit(w, format_args!("ldr w{dst}, [x{base}, x{idx}, lsl #2]"));
            }
            _ => {
                let w = 0xF860_7800 | (u32::from(idx) << 16) | (u32::from(base) << 5) | u32::from(dst);
                self.emit(w, format_args!("ldr x{dst}, [x{base}, x{idx}, lsl #3]"));
            }
        }
        if let Type::Int(w) = ty {
            if w.is_signed() && w.bits() < 64 {
                self.emit_extend(dst, dst, *w);
            }
        }
    }

    fn emit_store_element(&mut self, base: u8, idx: u8, val: u8, stride: u32) {
        match stride {
            1 => {
                let w = 0x3820_6800 | (u32::from(idx) << 16) | (u32::from(base) << 5) | u32::from(val);
                self.emit(w, format_args!("strb w{val}, [x{base}, x{idx}]"));
            }
            2 => {
                let w = 0x7820_7800 | (u32::from(idx) << 16) | (u32::from(base) << 5) | u32::from(val);
                self.emit(w, format_args!("strh w{val}, [x{base}, x{idx}, lsl #1]"));
            }
            4 => {
                let w = 0xB820_7800 | (u32::from(idx) << 16) | (u32::from(base) << 5) | u32::from(val);
                self.emit(w, format_args!("str w{val}, [x{base}, x{idx}, lsl #2]"));
            }
            _ => {
                let w = 0xF820_7800 | (u32::from(idx) << 16) | (u32::from(base) << 5) | u32::from(val);
                self.emit(w, format_args!("str x{val}, [x{base}, x{idx}, lsl #3]"));
            }
        }
    }

    fn emit_runtime_call(&mut self, helper: RuntimeHelper) {
        if let Some(syms) = &self.standalone_symbols {
            let addr = helper.address(syms) as u64;
            self.emit_mov_imm64(16, addr);
            self.emit(0xD63F_0200, format_args!("blr x16 // {helper:?}"));
        } else {
            self.runtime_fixups.push((self.words.len() * 4, helper));
            self.emit(0x9400_0000, format_args!("bl {helper:?}"));
        }
    }

    fn emit_bl_trampoline(&mut self, trampoline_byte_off: usize) {
        let delta = (trampoline_byte_off / 4) as i64 - self.words.len() as i64;
        self.emit(0x9400_0000 | ((delta as u32) & 0x03FF_FFFF), "bl trampoline");
    }

    fn emit_trap_call(&mut self, code: NativeTrapCode, detail_reg: u8, context_reg: Option<u8>) {
        if self.has_runtime {
            self.emit_mov_rr(1, detail_reg);
            if let Some(ctx) = context_reg {
                self.emit_mov_rr(2, ctx);
            } else {
                self.emit_mov_imm64(2, 0);
            }
            self.emit_mov_imm64(0, code as u32 as u64);
            self.emit_bl_trampoline(self.trampolines.raise_trap);
        } else {
            self.emit_trap();
        }
    }

    fn emit_object_constant(&mut self, constant: ArmObjectConstant, dst: u8) {
        let site = self.words.len() * 4;
        self.emit(0x9000_0000 | u32::from(dst), format_args!("adrp x{dst}, const"));
        self.emit(0x9100_0000 | (u32::from(dst) << 5) | u32::from(dst), format_args!("add x{dst}, x{dst}, :lo12:const"));
        self.object_constants.as_mut().expect("object mode").push((site, constant));
    }

    fn emit_type_tag(&mut self, ty: &Type, dst: u8, type_tags: &mut NativeTypeTags) -> u64 {
        let symbolic = ty.needs_exact_native_tag();
        if self.object_constants.is_some() && symbolic {
            let next = self.object_types.len() as u32;
            let idx = *self.object_types.entry(ty.clone()).or_insert(next);
            let site = self.words.len() * 4;
            for shift in [0u32, 16, 32, 48] {
                let op = if shift == 0 { 0xD280_0000 } else { 0xF280_0000 | ((shift / 16) << 21) };
                self.emit(op | u32::from(dst), format_args!("mov_tag x{dst}"));
            }
            self.object_type_sites.push((site, idx));
            match ty {
                Type::Fn { effects, .. } => !u64::from(effects.upper_bound().bits()),
                _ => u64::MAX,
            }
        } else {
            let tag = type_tags.tag(ty);
            self.emit_mov_imm64(dst, tag);
            native_cast_mask(tag)
        }
    }

    // =========================================================================
    // ARMv8-A 128-bit NEON SIMD Kernel Emitters (zero callee-saved vector regs!)
    // =========================================================================

    fn record_simd(&mut self, func: &SsaFunction, start: usize) {
        if let Some(locations) = &mut self.locations
            && let Some(inst) = func.blocks.iter().flat_map(|b| &b.insts).find(|inst| inst.origin != OriginId::DUMMY)
        {
            locations.record(start, self.words.len() * 4, inst.origin);
        }
    }

    fn try_emit_neon_idiom(&mut self, func: &SsaFunction) -> bool {
        if func.vector_idioms.len() != 1 || func.vectorizable_loops.len() != 1
            || func.params.len() > ARG_REGS.len()
            || (!self.has_runtime && func.params.iter().map(|(_, ty)| {
                1 + usize::from(matches!(ty, Type::Slice(_) | Type::ReadSlice(_)))
            }).sum::<usize>() > ARG_REGS.len())
        {
            return false;
        }
        let Some((first_param, Type::Slice(_) | Type::ReadSlice(_))) = func.params.first() else {
            return false;
        };
        if matches!(func.vector_idioms[0], LoopVectorIdiom::U64AffineTransform { .. }) {
            return false; // Handled by guarded prefix fast path before scalar prologue.
        }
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
                scale,
                bias,
                clamp_negative,
                ..
            } if func.params.len() == 1 && first_param == slice_param => {
                let Some(&init_val) = consts.get(init_acc) else { return false };
                if *clamp_negative {
                    self.emit_neon_clipped_qword_sum(init_val as u64, *scale, *bias);
                } else {
                    self.emit_neon_qword_sum(init_val as u64, *scale, *bias);
                }
                true
            }
            LoopVectorIdiom::ByteSumReduction { slice_param, init_acc, .. }
                if func.params.len() == 1 && first_param == slice_param =>
            {
                let Some(&init_val) = consts.get(init_acc) else { return false };
                self.emit_neon_byte_sum(init_val as u64);
                true
            }
            LoopVectorIdiom::ByteCountScan { slice_param, needle, init_cnt, .. }
                if first_param == slice_param =>
            {
                let Some(&init_val) = consts.get(init_cnt) else { return false };
                let needle_reg = if let Some(&c) = consts.get(needle) {
                    self.emit_mov_imm64(10, (c as u8) as u64);
                    true
                } else if func.params.len() == 2 && func.params[1].0 == *needle {
                    let arg_reg = if self.has_runtime { 1u8 } else { 2u8 };
                    self.emit(
                        0x9240_1C0A | (u32::from(arg_reg) << 5),
                        format_args!("and x10, x{arg_reg}, #0xff"),
                    );
                    true
                } else {
                    false
                };
                if needle_reg {
                    self.emit_neon_byte_count(init_val as u64);
                    true
                } else {
                    false
                }
            }
            LoopVectorIdiom::ByteFindScan { slice_param, needle, not_found, .. }
                if first_param == slice_param =>
            {
                let nf_imm = consts.get(not_found).copied();
                let nf_is_len = func.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                    i.result == *not_found
                        && matches!(i.op, InstOp::SliceLen(s) if s == *slice_param)
                });
                if nf_imm.is_none() && !nf_is_len {
                    return false;
                }
                let needle_ok = if let Some(&c) = consts.get(needle) {
                    self.emit_mov_imm64(10, (c as u8) as u64);
                    true
                } else if func.params.len() == 2 && func.params[1].0 == *needle {
                    let arg_reg = if self.has_runtime { 1u8 } else { 2u8 };
                    self.emit(
                        0x9240_1C0A | (u32::from(arg_reg) << 5),
                        format_args!("and x10, x{arg_reg}, #0xff"),
                    );
                    true
                } else {
                    false
                };
                if needle_ok {
                    self.emit_neon_byte_find(nf_imm);
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn emit_neon_slice_input(&mut self) {
        if self.has_runtime {
            self.emit_ldr_offset(8, 0, 16); // x8 = data_ptr
            self.emit_ldr_offset(9, 0, 8);  // x9 = len
        } else {
            self.emit_mov_rr(8, 0);
            self.emit_mov_rr(9, 1);
        }
    }

    fn emit_neon_ldr_q(&mut self, vt: u8, base: u8, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(16));
        let imm12 = byte_off / 16;
        self.emit(
            0x3DC0_0000 | (imm12 << 10) | (u32::from(base) << 5) | u32::from(vt),
            format_args!("ldr q{vt}, [x{base}, #{byte_off}]"),
        );
    }

    fn emit_neon_str_q(&mut self, vt: u8, base: u8, byte_off: u32) {
        debug_assert!(byte_off.is_multiple_of(16));
        let imm12 = byte_off / 16;
        self.emit(
            0x3D80_0000 | (imm12 << 10) | (u32::from(base) << 5) | u32::from(vt),
            format_args!("str q{vt}, [x{base}, #{byte_off}]"),
        );
    }

    fn emit_neon_ldr_d(&mut self, vt: u8, base: u8) {
        self.emit(
            0xFD40_0000 | (u32::from(base) << 5) | u32::from(vt),
            format_args!("ldr d{vt}, [x{base}]"),
        );
    }

    fn emit_neon_str_d(&mut self, vt: u8, base: u8) {
        self.emit(
            0xFD00_0000 | (u32::from(base) << 5) | u32::from(vt),
            format_args!("str d{vt}, [x{base}]"),
        );
    }

    fn emit_neon_movi_zero(&mut self, vd: u8) {
        self.emit(0x6F00_E400 | u32::from(vd), format_args!("movi v{vd}.2d, #0"));
    }

    fn emit_neon_add_2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4EE0_8400 | (u32::from(vm) << 16) | (u32::from(vn) << 5) | u32::from(vd),
            format_args!("add v{vd}.2d, v{vn}.2d, v{vm}.2d"),
        );
    }

    fn emit_neon_shl_2d(&mut self, vd: u8, vn: u8, shift: u8) {
        if shift != 0 {
            let imm = (64 + u32::from(shift)) & 0x7F;
            self.emit(
                0x4F00_5400 | (imm << 16) | (u32::from(vn) << 5) | u32::from(vd),
                format_args!("shl v{vd}.2d, v{vn}.2d, #{shift}"),
            );
        } else if vd != vn {
            self.emit(
                0x4EA0_1C00 | (u32::from(vn) << 16) | (u32::from(vn) << 5) | u32::from(vd),
                format_args!("mov v{vd}.16b, v{vn}.16b"),
            );
        }
    }

    fn emit_neon_affine_constants(&mut self, scale: u64, bias: u64) {
        if scale.count_ones() > 2 {
            if scale as u32 != 0 {
                self.emit_mov_imm64(12, scale as u32 as u64);
                self.emit(0x0E04_0C00 | (12 << 5) | 3, "dup v3.2s, w12");
            }
            if scale >> 32 != 0 {
                self.emit_mov_imm64(12, scale >> 32);
                self.emit(0x0E04_0C00 | (12 << 5) | 4, "dup v4.2s, w12");
            }
        }
        if bias != 0 {
            self.emit_mov_imm64(12, bias);
            self.emit(0x4E08_0C00 | (12 << 5) | 5, "dup v5.2d, x12");
        }
    }

    /// Transform `v0.2d = v0.2d * scale + bias` (modulo 2^64) using scratch `v1, v2`
    /// and preloaded constants `v3.2s = k_lo`, `v4.2s = k_hi`, `v5.2d = bias`.
    fn emit_neon_affine_arith(&mut self, scale: u64, bias: u64) {
        match scale.count_ones() {
            0 => self.emit_neon_movi_zero(0),
            1 => self.emit_neon_shl_2d(0, 0, scale.trailing_zeros() as u8),
            2 => {
                let low = scale.trailing_zeros() as u8;
                let high = (63 - scale.leading_zeros()) as u8;
                self.emit_neon_shl_2d(0, 0, low);
                self.emit_neon_shl_2d(1, 0, high - low);
                self.emit_neon_add_2d(0, 0, 1);
            }
            _ => {
                // x*k mod 2^64 = x_lo*k_lo + ((x_hi*k_lo + x_lo*k_hi) << 32)
                self.emit(0x0EA1_2800 | (0 << 5) | 1, "xtn v1.2s, v0.2d");
                if scale as u32 == 0 {
                    // Only k_hi != 0: (x_lo * k_hi) << 32
                    self.emit(0x2EA0_C000 | (4 << 16) | (1 << 5) | 0, "umull v0.2d, v1.2s, v4.2s");
                    self.emit_neon_shl_2d(0, 0, 32);
                } else {
                    self.emit(0x0F20_8400 | (0 << 5) | 2, "shrn v2.2s, v0.2d, #32");
                    self.emit(0x2EA0_C000 | (3 << 16) | (2 << 5) | 0, "umull v0.2d, v2.2s, v3.2s");
                    if scale >> 32 != 0 {
                        self.emit(0x2EA0_8000 | (4 << 16) | (1 << 5) | 0, "umlal v0.2d, v1.2s, v4.2s");
                    }
                    self.emit_neon_shl_2d(0, 0, 32);
                    self.emit(0x2EA0_8000 | (3 << 16) | (1 << 5) | 0, "umlal v0.2d, v1.2s, v3.2s");
                }
            }
        }
        if bias != 0 {
            self.emit_neon_add_2d(0, 0, 5);
        }
    }

    fn emit_neon_bcond(&mut self, cond: u8) -> usize {
        let pos = self.words.len();
        self.emit(0x5400_0000 | u32::from(cond), format_args!("b.cc_{cond}"));
        pos
    }

    /// NEON 16-byte/iter first-index byte search (`ldr q0` + `cmeq.16b` + `umaxv` + `rbit`/`clz`).
    /// Expects `x10 = needle & 0xff`.
    fn emit_neon_byte_find(&mut self, not_found_imm: Option<i64>) {
        self.emit_neon_slice_input(); // x8 = ptr, x9 = len
        self.emit(0x4E01_0D41, "dup v1.16b, w10");
        self.emit_mov_imm64(11, 0); // x11 = i

        let vec_loop = self.words.len();
        self.emit_xrr(0xCB00_0000, "sub", 12, 9, 11); // x12 = len - i
        self.emit_cmp_imm(12, 16, false);
        let to_tail = self.emit_neon_bcond(3); // b.lo .tail
        self.emit_xrr(0x8B00_0000, "add", 13, 8, 11);
        self.emit_neon_ldr_q(0, 13, 0);
        self.emit(0x6E21_8C00, "cmeq v0.16b, v0.16b, v1.16b");
        self.emit(0x6E30_A802, "umaxv b2, v0.16b");
        self.emit(0x0E01_3C4E, "umov w14, v2.b[0]");
        let found_vec = self.words.len();
        self.emit(0x3500_000E, "cbnz w14, .found_vec");
        self.emit_add_imm(11, 11, 16);
        let b_back = (vec_loop as i64 - self.words.len() as i64) as u32;
        self.emit(0x1400_0000 | (b_back & 0x03FF_FFFF), "b .vec_loop");

        // .found_vec: extract exact lowest matching lane (0..15) via umov + rbit + clz >> 3
        let fv_pos = self.words.len();
        let fv_delta = (fv_pos as i64 - found_vec as i64) as u32;
        self.words[found_vec] = 0x3500_000E | ((fv_delta & 0x7FFFF) << 5);
        self.emit(0x4E08_3C0E, "umov x14, v0.d[0]");
        let in_low8 = self.words.len();
        self.emit(0xB500_000E, "cbnz x14, .low8");
        self.emit(0x4E18_3C0E, "umov x14, v0.d[1]");
        self.emit_add_imm(11, 11, 8);
        let low8_pos = self.words.len();
        let l8_delta = (low8_pos as i64 - in_low8 as i64) as u32;
        self.words[in_low8] = 0xB500_000E | ((l8_delta & 0x7FFFF) << 5);
        self.emit(0xDAC0_01CE, "rbit x14, x14");
        self.emit(0xDAC0_11CE, "clz x14, x14");
        self.emit(0xD343_FDCE, "lsr x14, x14, #3");
        self.emit_xrr(0x8B00_0000, "add", 0, 11, 14);
        self.emit(0xD65F_03C0, "ret");

        // .tail: scalar scan
        self.patch_neon_bcond(to_tail, self.words.len());
        let tail_loop = self.words.len();
        self.emit_cmp(11, 9);
        let not_found_b = self.emit_neon_bcond(2); // b.hs .not_found
        self.emit(0x386B_690E, "ldrb w14, [x8, x11]");
        self.emit_cmp(14, 10);
        let found_tail = self.emit_neon_bcond(0); // b.eq .found_tail
        self.emit_add_imm(11, 11, 1);
        let tb_back = (tail_loop as i64 - self.words.len() as i64) as u32;
        self.emit(0x1400_0000 | (tb_back & 0x03FF_FFFF), "b .tail_loop");

        // .found_tail:
        self.patch_neon_bcond(found_tail, self.words.len());
        self.emit_mov_rr(0, 11);
        self.emit(0xD65F_03C0, "ret");

        // .not_found:
        self.patch_neon_bcond(not_found_b, self.words.len());
        if let Some(imm) = not_found_imm {
            self.emit_mov_imm64(0, imm as u64);
        } else {
            self.emit_mov_rr(0, 9);
        }
        self.emit(0xD65F_03C0, "ret");
    }

    fn patch_neon_bcond(&mut self, pos: usize, target: usize) {
        let delta = target as i64 - pos as i64;
        self.words[pos] = (self.words[pos] & 0xFF00_001F) | (((delta as u32) & 0x7FFFF) << 5);
    }

    fn emit_neon_cbz(&mut self, reg: u8) -> usize {
        let pos = self.words.len();
        self.emit(0xB400_0000 | u32::from(reg), format_args!("cbz x{reg}"));
        pos
    }

    fn patch_neon_cbz(&mut self, pos: usize, target: usize) {
        let delta = target as i64 - pos as i64;
        self.words[pos] = (self.words[pos] & 0xFF00_001F) | (((delta as u32) & 0x7FFFF) << 5);
    }

    fn emit_neon_cbnz_to(&mut self, reg: u8, target: usize) {
        let delta = target as i64 - self.words.len() as i64;
        self.emit(
            0xB500_0000 | (((delta as u32) & 0x7FFFF) << 5) | u32::from(reg),
            format_args!("cbnz x{reg}, loop"),
        );
    }

    fn emit_neon_b_to(&mut self, target: usize) {
        let delta = target as i64 - self.words.len() as i64;
        self.emit(0x1400_0000 | ((delta as u32) & 0x03FF_FFFF), "b loop");
    }

    /// ARMv8-A 4x-unrolled 64-byte/iter NEON packed U64/I64 sum reduction.
    fn emit_neon_qword_sum(&mut self, init_acc: u64, scale: u64, bias: u64) {
        self.emit_neon_slice_input(); // x8 = ptr, x9 = len
        if bias != 0 {
            self.emit_mov_rr(11, 9); // preserve original len for bias * len
        }
        for v in 0..4u8 {
            self.emit_neon_movi_zero(v);
        }
        self.emit(0xF100_213F, "cmp x9, #8");
        let jb_scalar = self.emit_neon_bcond(3); // b.lo
        self.emit(0xD100_2129, "sub x9, x9, #8");
        let vec_loop = self.words.len();
        for acc in 0..4u8 {
            self.emit_neon_ldr_q(4 + acc, 8, u32::from(acc) * 16);
            self.emit_neon_add_2d(acc, acc, 4 + acc);
        }
        self.emit(0x9101_0108, "add x8, x8, #64");
        self.emit(0xF100_2129, "subs x9, x9, #8");
        let jae = self.emit_neon_bcond(2); // b.hs
        self.patch_neon_bcond(jae, vec_loop);
        self.emit(0x9100_2129, "add x9, x9, #8");
        let scalar_off = self.words.len();
        self.patch_neon_bcond(jb_scalar, scalar_off);

        // Horizontal reduction: v0 = (v0+v1) + (v2+v3); addp d0, v0.2d; fmov x0, d0
        self.emit_neon_add_2d(0, 0, 1);
        self.emit_neon_add_2d(2, 2, 3);
        self.emit_neon_add_2d(0, 0, 2);
        self.emit(0x5EF1_B800, "addp d0, v0.2d");
        self.emit(0x9E66_0000, "fmov x0, d0");

        let done_z = self.emit_neon_cbz(9);
        let tail = self.words.len();
        self.emit(0xF840_850A, "ldr x10, [x8], #8");
        self.emit_xrr(0x8B00_0000, "add", 0, 0, 10);
        self.emit(0xD100_0529, "sub x9, x9, #1");
        self.emit_neon_cbnz_to(9, tail);
        let after_tail = self.words.len();
        self.patch_neon_cbz(done_z, after_tail);

        if scale != 1 {
            self.emit_mov_imm64(10, scale);
            self.emit_xrr(0x9B00_7C00, "mul", 0, 0, 10);
        }
        if bias != 0 {
            self.emit_mov_imm64(10, bias);
            self.emit_xrr(0x9B00_7C00, "mul", 11, 11, 10);
            self.emit_xrr(0x8B00_0000, "add", 0, 0, 11);
        }
        if init_acc != 0 {
            self.emit_mov_imm64(10, init_acc);
            self.emit_xrr(0x8B00_0000, "add", 0, 0, 10);
        }
        self.emit(0xD65F_03C0, "ret");
    }

    /// ARMv8-A NEON packed signed zero-floor (`max(x * scale + bias, 0)`) reduction using `CMGT #0 + AND`.
    fn emit_neon_clipped_qword_sum(&mut self, init_acc: u64, scale: u64, bias: u64) {
        self.emit_neon_slice_input(); // x8 = ptr, x9 = len
        self.emit_neon_affine_constants(scale, bias);
        self.emit_neon_movi_zero(6); // v6.2d = accumulator
        self.emit(0xF100_093F, "cmp x9, #2");
        let jb_tail = self.emit_neon_bcond(3); // b.lo
        self.emit(0xD100_0929, "sub x9, x9, #2");
        let pair_loop = self.words.len();
        self.emit_neon_ldr_q(0, 8, 0);
        self.emit_neon_affine_arith(scale, bias);
        self.emit(0x4EE0_8801, "cmgt v1.2d, v0.2d, #0");
        self.emit(0x4E21_1C00, "and v0.16b, v0.16b, v1.16b");
        self.emit_neon_add_2d(6, 6, 0);
        self.emit(0x9100_4108, "add x8, x8, #16");
        self.emit(0xF100_0929, "subs x9, x9, #2");
        let jae = self.emit_neon_bcond(2);
        self.patch_neon_bcond(jae, pair_loop);
        self.emit(0x9100_0929, "add x9, x9, #2");
        let tail_off = self.words.len();
        self.patch_neon_bcond(jb_tail, tail_off);

        self.emit(0x5EF1_B8C0, "addp d0, v6.2d");
        self.emit(0x9E66_0000, "fmov x0, d0");
        let even = self.emit_neon_cbz(9);
        self.emit_neon_ldr_d(0, 8);
        self.emit_neon_affine_arith(scale, bias);
        self.emit(0x4EE0_8801, "cmgt v1.2d, v0.2d, #0");
        self.emit(0x4E21_1C00, "and v0.16b, v0.16b, v1.16b");
        self.emit(0x9E66_000A, "fmov x10, d0");
        self.emit_xrr(0x8B00_0000, "add", 0, 0, 10);
        let after_even = self.words.len();
        self.patch_neon_cbz(even, after_even);
        if init_acc != 0 {
            self.emit_mov_imm64(10, init_acc);
            self.emit_xrr(0x8B00_0000, "add", 0, 0, 10);
        }
        self.emit(0xD65F_03C0, "ret");
    }

    /// ARMv8-A 4x-unrolled 64-byte/iter NEON `UADALP + UADDLV` unsigned byte sum reduction!
    fn emit_neon_byte_sum(&mut self, init_acc: u64) {
        self.emit_neon_slice_input(); // x8 = ptr, x9 = len
        self.emit_mov_imm64(0, init_acc); // x0 = running total

        // Outer chunk loop: while x9 >= 64, process min(x9 >> 6, 127) chunks (max 127*510 < 65535 per H lane!)
        let outer = self.words.len();
        self.emit(0xF101_013F, "cmp x9, #64");
        let jb_res = self.emit_neon_bcond(3); // b.lo
        self.emit(0xD346_FD2B, "lsr x11, x9, #6");
        self.emit(0xF101_FD7F, "cmp x11, #127");
        let le_127 = self.emit_neon_bcond(9); // b.ls
        self.emit_mov_imm64(11, 127);
        let cap_done = self.words.len();
        self.patch_neon_bcond(le_127, cap_done);
        self.emit(0xD37A_E56C, "lsl x12, x11, #6");
        self.emit_xrr(0xCB00_0000, "sub", 9, 9, 12); // x9 -= x11 * 64
        for v in 0..4u8 {
            self.emit_neon_movi_zero(v);
        }
        let inner = self.words.len();
        for acc in 0..4u8 {
            self.emit_neon_ldr_q(4 + acc, 8, u32::from(acc) * 16);
            // uadalp v[acc].8h, v[4+acc].16b
            self.emit(
                0x6E20_6800 | (u32::from(4 + acc) << 5) | u32::from(acc),
                format_args!("uadalp v{acc}.8h, v{}.16b", 4 + acc),
            );
        }
        self.emit(0x9101_0108, "add x8, x8, #64");
        self.emit(0xD100_056B, "sub x11, x11, #1");
        self.emit_neon_cbnz_to(11, inner);
        // Flush 4x 8H accumulators via uaddlv s4, v[acc].8h -> fmov w12, s4 -> add x0, x0, x12
        for acc in 0..4u8 {
            self.emit(
                0x6E70_3800 | (u32::from(acc) << 5) | 4,
                format_args!("uaddlv s4, v{acc}.8h"),
            );
            self.emit(0x1E26_008C, "fmov w12, s4");
            self.emit_xrr(0x8B00_0000, "add", 0, 0, 12);
        }
        self.emit_neon_b_to(outer);

        let res_off = self.words.len();
        self.patch_neon_bcond(jb_res, res_off);
        // 16-byte residual loop
        let res_loop = self.words.len();
        self.emit(0xF100_413F, "cmp x9, #16");
        let jb_tail = self.emit_neon_bcond(3);
        self.emit_neon_ldr_q(4, 8, 0);
        self.emit(0x6E30_3884, "uaddlv h4, v4.16b");
        self.emit(0x0E02_3C8C, "umov w12, v4.h[0]");
        self.emit_xrr(0x8B00_0000, "add", 0, 0, 12);
        self.emit(0x9100_4108, "add x8, x8, #16");
        self.emit(0xD100_4129, "sub x9, x9, #16");
        self.emit_neon_b_to(res_loop);

        let tail_entry = self.words.len();
        self.patch_neon_bcond(jb_tail, tail_entry);
        let done_z = self.emit_neon_cbz(9);
        let tail_lp = self.words.len();
        self.emit(0x3840_150C, "ldrb w12, [x8], #1");
        self.emit_xrr(0x8B00_0000, "add", 0, 0, 12);
        self.emit(0xD100_0529, "sub x9, x9, #1");
        self.emit_neon_cbnz_to(9, tail_lp);
        let end_off = self.words.len();
        self.patch_neon_cbz(done_z, end_off);
        self.emit(0xD65F_03C0, "ret");
    }

    /// ARMv8-A 2x-unrolled 32-byte/iter NEON `CMEQ.16B + SUB.16B + UADDLV` byte-count scanner!
    /// Precondition: masked needle byte is in `x10`.
    fn emit_neon_byte_count(&mut self, init_cnt: u64) {
        self.emit_neon_slice_input(); // x8 = ptr, x9 = len
        self.emit_mov_imm64(0, init_cnt);
        // Broadcast needle byte in w10 to all 16 lanes of v5.16b
        self.emit(0x4E01_0C00 | (10 << 5) | 5, "dup v5.16b, w10");

        let outer = self.words.len();
        self.emit(0xF100_813F, "cmp x9, #32");
        let jb_tail = self.emit_neon_bcond(3); // b.lo
        self.emit(0xD345_FD2B, "lsr x11, x9, #5");
        self.emit(0xF101_FD7F, "cmp x11, #127");
        let le_127 = self.emit_neon_bcond(9); // b.ls
        self.emit_mov_imm64(11, 127);
        let cap_done = self.words.len();
        self.patch_neon_bcond(le_127, cap_done);
        self.emit(0xD37B_E96C, "lsl x12, x11, #5");
        self.emit_xrr(0xCB00_0000, "sub", 9, 9, 12);
        self.emit_neon_movi_zero(0);
        self.emit_neon_movi_zero(1);
        let inner = self.words.len();
        self.emit_neon_ldr_q(2, 8, 0);
        self.emit(0x6E25_8C42, "cmeq v2.16b, v2.16b, v5.16b");
        self.emit(0x6E22_8400, "sub v0.16b, v0.16b, v2.16b");
        self.emit_neon_ldr_q(3, 8, 16);
        self.emit(0x6E25_8C63, "cmeq v3.16b, v3.16b, v5.16b");
        self.emit(0x6E23_8421, "sub v1.16b, v1.16b, v3.16b");
        self.emit(0x9100_8108, "add x8, x8, #32");
        self.emit(0xD100_056B, "sub x11, x11, #1");
        self.emit_neon_cbnz_to(11, inner);
        // Flush: add v0.16b, v0.16b, v1.16b; uaddlv h0, v0.16b; umov w12, v0.h[0]; add x0, x0, x12
        self.emit(0x4E21_8400, "add v0.16b, v0.16b, v1.16b");
        self.emit(0x6E30_3800, "uaddlv h0, v0.16b");
        self.emit(0x0E02_3C0C, "umov w12, v0.h[0]");
        self.emit_xrr(0x8B00_0000, "add", 0, 0, 12);
        self.emit_neon_b_to(outer);

        let tail_entry = self.words.len();
        self.patch_neon_bcond(jb_tail, tail_entry);
        let done_z = self.emit_neon_cbz(9);
        let tail_lp = self.words.len();
        self.emit(0x3840_150C, "ldrb w12, [x8], #1");
        self.emit(0xEB0A_019F, "cmp x12, x10");
        self.emit(0x9A9F_17EC, "cset x12, eq");
        self.emit_xrr(0x8B00_0000, "add", 0, 0, 12);
        self.emit(0xD100_0529, "sub x9, x9, #1");
        self.emit_neon_cbnz_to(9, tail_lp);
        let end_off = self.words.len();
        self.patch_neon_cbz(done_z, end_off);
        self.emit(0xD65F_03C0, "ret");
    }

    /// Guarded ARMv8-A NEON packed U64 affine transform (`dst[i] = src[i]*scale + bias`).
    /// Preserves all argument registers (`x0..x3`) until every length/alias guard succeeds.
    fn emit_neon_u64_affine(&mut self, dst_index: usize, backward: bool, scale: u64, bias: u64, frame: A64Frame) {
        let words = if self.has_runtime { 1u8 } else { 2u8 };
        let dst_arg = (dst_index as u8) * words;
        let src_arg = ((1 - dst_index) as u8) * words;
        if self.has_runtime {
            self.emit_ldr_offset(9, src_arg, 8); // x9 = src_len
        } else {
            self.emit_mov_rr(9, src_arg + 1);
        }
        self.emit(0xF100_093F, "cmp x9, #2");
        let too_small = self.emit_neon_bcond(3); // b.lo
        if self.has_runtime {
            self.emit_ldr_offset(10, dst_arg, 8); // x10 = dst_len
            self.emit(0xEB09_015F, "cmp x10, x9");
        } else {
            let dl = dst_arg + 1;
            self.emit(0xEB09_001F | (u32::from(dl) << 5), format_args!("cmp x{dl}, x9"));
        }
        let too_short = self.emit_neon_bcond(3); // b.lo

        // Load data pointers into x10 (dst) and x11 (src)
        if self.has_runtime {
            self.emit_ldr_offset(10, dst_arg, 16);
            self.emit_ldr_offset(11, src_arg, 16);
        } else {
            self.emit_mov_rr(10, dst_arg);
            self.emit_mov_rr(11, src_arg);
        }
        // Alias guard: safe ordered overlap (dst <= src for forward, dst >= src for backward)
        // OR disjoint accessed ranges: ((later - earlier) >> 3) >= len.
        let (later, earlier) = if backward { (11u8, 10u8) } else { (10u8, 11u8) };
        self.emit(
            0xEB00_001F | (u32::from(earlier) << 16) | (u32::from(later) << 5),
            format_args!("cmp x{later}, x{earlier}"),
        );
        let ordered = self.emit_neon_bcond(9); // b.ls
        self.emit_xrr(0xCB00_0000, "sub", 12, later, earlier);
        self.emit(0xD343_FD8C, "lsr x12, x12, #3");
        self.emit(0xEB09_019F, "cmp x12, x9");
        let overlap = self.emit_neon_bcond(3); // b.lo
        let guards_ok = self.words.len();
        self.patch_neon_bcond(ordered, guards_ok);

        // Guards passed! Commit leaf NEON execution.
        self.emit_neon_affine_constants(scale, bias);
        if backward {
            // Advance x10, x11 to one past the last element: ptr += len * 8
            self.emit(0xD37D_F12C, "lsl x12, x9, #3");
            self.emit_xrr(0x8B00_0000, "add", 10, 10, 12);
            self.emit_xrr(0x8B00_0000, "add", 11, 11, 12);
        }
        // 2x-unrolled 4-element (32-byte) loop
        self.emit(0xF100_113F, "cmp x9, #4");
        let below_4 = self.emit_neon_bcond(3);
        self.emit(0xD100_1129, "sub x9, x9, #4");
        let loop4 = self.words.len();
        for step in 0..2u32 {
            if backward {
                self.emit(0xD100_414A, "sub x10, x10, #16");
                self.emit(0xD100_416B, "sub x11, x11, #16");
            }
            let off = if backward { 0 } else { step * 16 };
            if scale != 0 {
                self.emit_neon_ldr_q(0, 11, off);
            }
            self.emit_neon_affine_arith(scale, bias);
            self.emit_neon_str_q(0, 10, off);
        }
        if !backward {
            self.emit(0x9100_814A, "add x10, x10, #32");
            self.emit(0x9100_816B, "add x11, x11, #32");
        }
        self.emit(0xF100_1129, "subs x9, x9, #4");
        let ge_4 = self.emit_neon_bcond(2);
        self.patch_neon_bcond(ge_4, loop4);
        self.emit(0x9100_1129, "add x9, x9, #4");
        let after_4 = self.words.len();
        self.patch_neon_bcond(below_4, after_4);

        // 2-element pair
        self.emit(0xF100_093F, "cmp x9, #2");
        let below_2 = self.emit_neon_bcond(3);
        self.emit(0xD100_0929, "sub x9, x9, #2");
        if backward {
            self.emit(0xD100_414A, "sub x10, x10, #16");
            self.emit(0xD100_416B, "sub x11, x11, #16");
        }
        if scale != 0 {
            self.emit_neon_ldr_q(0, 11, 0);
        }
        self.emit_neon_affine_arith(scale, bias);
        self.emit_neon_str_q(0, 10, 0);
        if !backward {
            self.emit(0x9100_414A, "add x10, x10, #16");
            self.emit(0x9100_416B, "add x11, x11, #16");
        }
        let after_2 = self.words.len();
        self.patch_neon_bcond(below_2, after_2);

        // 1-element scalar tail via D0
        let done_z = self.emit_neon_cbz(9);
        if backward {
            self.emit(0xD100_214A, "sub x10, x10, #8");
            self.emit(0xD100_216B, "sub x11, x11, #8");
        }
        if scale != 0 {
            self.emit_neon_ldr_d(0, 11);
        }
        self.emit_neon_affine_arith(scale, bias);
        self.emit_neon_str_d(0, 10);
        let done_off = self.words.len();
        self.patch_neon_cbz(done_z, done_off);
        self.emit_mov_imm64(0, 0);
        self.emit_epilogue(frame, 0);
        self.emit(0xD65F_03C0, "ret");

        let scalar = self.words.len();
        for g in [too_small, too_short, overlap] {
            self.patch_neon_bcond(g, scalar);
        }
    }

    fn emit_aggregate_staging(
        &mut self,
        fields: &[ValueId],
        base: u32,
        types: &HashMap<ValueId, Type>,
        slots: &HashMap<ValueId, Location>,
        saved_bytes: u32,
    ) -> u32 {
        let bitmap_base = base + (fields.len() as u32) * 8;
        for (word, chunk) in fields.chunks(64).enumerate() {
            let mut bits = 0u64;
            for (bit, &field) in chunk.iter().enumerate() {
                if types.get(&field).is_some_and(|t| {
                    type_is_gc_heap_ref(t)
                        || (self.has_runtime
                            && !self.hosted_runtime
                            && matches!(
                                t,
                                Type::BigInt
                                    | Type::FrozenBuffer(_)
                                    | Type::Slice(_)
                                    | Type::ReadSlice(_)
                            ))
                }) {
                    bits |= 1 << bit;
                }
                let fr = self.load_value(field, slots, 10, saved_bytes);
                self.emit_stack(false, fr, base + ((word * 64 + bit) * 8) as u32);
            }
            self.emit_mov_imm64(9, bits);
            self.emit_stack(false, 9, bitmap_base + (word * 8) as u32);
        }
        bitmap_base
    }
}

fn patch_adr_word(words: &mut [u32], widx: usize, target_word: usize) -> Result<(), String> {
    let byte_delta = (target_word as i64 - widx as i64) * 4;
    let abs_delta: u32 = byte_delta
        .unsigned_abs()
        .try_into()
        .map_err(|_| format!("AArch64 PC-relative address out of 4 GiB range at byte {}", widx * 4))?;
    let lo = abs_delta & 0xFFFF;
    let hi = (abs_delta >> 16) & 0xFFFF;
    words[widx] = 0x1000_0000; // adr x0, #0
    words[widx + 1] = 0xD280_0009 | (lo << 5); // movz x9, #lo
    words[widx + 2] = 0xF2A0_0009 | (hi << 5); // movk x9, #hi, lsl #16
    words[widx + 3] = if byte_delta >= 0 { 0x8B09_0000 } else { 0xCB09_0000 }; // add/sub x0, x0, x9
    Ok(())
}

// SP + argument area is invariant across tail transfers; the final callee
// releases its area instead of leaving arity-specific cleanup to its caller.
fn stack_arg_bytes(arity: usize) -> u32 {
    (arity.saturating_sub(ARG_REGS.len()).next_multiple_of(2) * 8) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use flisp_common::OriginId;
    use flisp_ir::{
        BasicBlock, BindingId, BlockId, DescId, EntryConvention, FuncId, SsaFunction, SsaInst,
        SsaModule, Terminator, TypeId,
    };

    #[test]
    fn twelve_word_tail_forwarding_needs_only_the_branch() {
        let function = SsaFunction {
            id: FuncId(0),
            binding_id: BindingId(0),
            name: "forward".into(),
            params: (0..12).map(|i| (ValueId(i), Type::Int(IntWidth::I64))).collect(),
            param_names: Vec::new(),
            ret_ty: Type::Int(IntWidth::I64),
            effects: flisp_common::EffectSet::PURE,
            entry_conv: EntryConvention::TypedNative,
            is_exported: true,
            is_closure_fn: false,
            optional_payload_params: Vec::new(),
            vectorizable_loops: Vec::new(),
            vector_idioms: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                params: vec![],
                insts: vec![],
                term: Terminator::TailCallDirect {
                    func: FuncId(0),
                    args: (0..12).map(ValueId).collect(),
                    origin: OriginId::DUMMY,
                },
            }],
            next_value: 12,
        };
        let mut cg = Aarch64Codegen::new_relocatable_runtime();
        cg.collect_debug_locations();
        let out = cg.compile_functions([&function].into_iter(), false).unwrap();
        let start = out.func_id_offsets[&function.id];
        assert_eq!(&out.code[start..], &0x1400_0000u32.to_le_bytes());
    }

    #[test]
    fn hosted_aarch64_aggregate_staging_does_not_mark_bigint_as_gc_ref() {
        let b0 = BlockId(0);
        let p0 = ValueId(0);
        let r0 = ValueId(1);
        let func = SsaFunction {
            id: FuncId(0),
            binding_id: BindingId(0),
            name: "make_box".into(),
            params: vec![(p0, Type::BigInt)],
            param_names: vec!["b".into()],
            ret_ty: Type::Any,
            effects: flisp_common::EffectSet::ALLOC,
            entry_conv: EntryConvention::TypedNative,
            is_exported: true,
            is_closure_fn: false,
            optional_payload_params: Vec::new(),
            vectorizable_loops: Vec::new(),
            vector_idioms: Vec::new(),
            blocks: vec![BasicBlock {
                id: b0,
                params: vec![],
                insts: vec![SsaInst {
                    result: r0,
                    ty: Type::Any,
                    effect: flisp_common::EffectSet::ALLOC,
                    op: InstOp::AllocRecord { type_id: TypeId(0), desc_id: DescId(0), fields: vec![p0] },
                    origin: OriginId::DUMMY,
                }],
                term: Terminator::Return(r0),
            }],
            next_value: 2,
        };
        let module = SsaModule {
            name: "a64_hosted_big".into(),
            descriptors: Vec::new(),
            functions: vec![func],
            entry_func: Some(FuncId(0)),
            init_func: None,
        };

        let mut hosted = Aarch64Codegen {
            has_runtime: true,
            hosted_runtime: true,
            ..Aarch64Codegen::new()
        };
        hosted.collect_assembly_listing();
        let hosted_out = hosted.compile_module(&module);
        let mut standalone = Aarch64Codegen::new_relocatable_runtime();
        standalone.collect_assembly_listing();
        let standalone_out = standalone.compile_module(&module);

        assert!(
            hosted_out.asm_listing.contains("movz x9, #0"),
            "hosted AArch64 must emit 0 bitmap for BigInt field:\n{}",
            hosted_out.asm_listing
        );
        assert!(
            standalone_out.asm_listing.contains("movz x9, #1"),
            "standalone AArch64 must emit 1 bitmap for BigInt field:\n{}",
            standalone_out.asm_listing
        );
    }
}
