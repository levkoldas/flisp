use std::collections::BTreeMap;
use std::ops::Range;

/// A resolved source location for an instruction in the ELF `.text` section.
#[derive(Clone, Copy, Debug)]
pub struct DebugLine<'a> {
    /// Byte offset from the beginning of `.text`.
    pub offset: usize,
    /// Full or relative path, nonempty and without NUL bytes.
    pub file: &'a str,
    /// One-based source line, or zero for an instruction with no source line.
    pub line: u32,
    /// One-based source column, or zero for the left edge.
    pub column: u32,
}

/// Compact DWARF base type descriptor emitted as `DW_TAG_base_type`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum DebugType {
    I64,
    U64,
    I32,
    U32,
    I16,
    U16,
    I8,
    U8,
    F64,
    F32,
    Bool,
    Char,
    Pointer,
}

impl DebugType {
    pub fn from_ir(ty: &flisp_ir::Type) -> Self {
        use flisp_ir::{FloatWidth, IntWidth, Type};
        match ty {
            Type::Int(IntWidth::I64 | IntWidth::ISize) => Self::I64,
            Type::Int(IntWidth::U64 | IntWidth::USize) => Self::U64,
            Type::Int(IntWidth::I32) => Self::I32,
            Type::Int(IntWidth::U32) => Self::U32,
            Type::Int(IntWidth::I16) => Self::I16,
            Type::Int(IntWidth::U16) => Self::U16,
            Type::Int(IntWidth::I8) => Self::I8,
            Type::Int(IntWidth::U8) => Self::U8,
            Type::Float(FloatWidth::F64) => Self::F64,
            Type::Float(FloatWidth::F32) => Self::F32,
            Type::Bool => Self::Bool,
            Type::Char => Self::Char,
            _ => Self::Pointer,
        }
    }

    fn meta(self, address_size: u8) -> (&'static str, u8, u8) {
        // DWARF 4 §7.8 base type encodings:
        // address=0x01, boolean=0x02, float=0x04, signed=0x05, unsigned=0x07, UTF=0x10
        match self {
            Self::I64 => ("I64", 0x05, 8),
            Self::U64 => ("U64", 0x07, 8),
            Self::I32 => ("I32", 0x05, 4),
            Self::U32 => ("U32", 0x07, 4),
            Self::I16 => ("I16", 0x05, 2),
            Self::U16 => ("U16", 0x07, 2),
            Self::I8 => ("I8", 0x05, 1),
            Self::U8 => ("U8", 0x07, 1),
            Self::F64 => ("F64", 0x04, 8),
            Self::F32 => ("F32", 0x04, 4),
            Self::Bool => ("Bool", 0x02, 1),
            Self::Char => ("Char", 0x10, 4),
            Self::Pointer => ("Ptr", 0x01, address_size),
        }
    }
}

/// DWARF `DW_AT_location` expression for a parameter or local variable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DebugLoc {
    #[default]
    None,
    /// Value lives in DWARF register `reg` (`DW_OP_regN`).
    Reg(u8),
    /// Value lives at signed byte offset relative to `DW_AT_frame_base` (`DW_OP_fbreg`).
    Fbreg(i64),
}

/// Typed parameter or local variable emitted under a `DW_TAG_subprogram`.
#[derive(Clone, Copy, Debug)]
pub struct DebugVar<'a> {
    pub name: &'a str,
    pub ty: DebugType,
    pub loc: DebugLoc,
    /// Optional bounded PC range `(start_offset, end_offset)` relative to `.text`
    /// emitted into `.debug_loc` via `DW_FORM_sec_offset` when present.
    pub live_range: Option<(usize, usize)>,
}

/// Prologue Call Frame Information recorded by native backends for `.debug_frame`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DebugCfi<'a> {
    /// Stack allocation in bytes (`sub rsp, frame_size`).
    pub frame_size: u32,
    /// Byte offset from function start immediately after `sub rsp, frame_size`.
    pub prolog_alloc_offset: u8,
    /// Offset after `RBP` is established when deferred past nonvolatile pushes (Win64 ABI); `0` = SysV `+4`.
    pub fp_set_offset: u8,
    /// Optional 8-byte alignment pad emitted before establishing `RBP` (Win64 ABI).
    pub pre_fp_alloc: u32,
    pub pre_fp_alloc_offset: u8,
    /// `(offset_after_save, dwarf_reg_num, cfa_byte_offset)` for callee-saved registers.
    pub saved_regs: &'a [(u8, u8, i32)],
}

/// Source locations for a physical function in `.text`.
#[derive(Clone, Copy, Debug)]
pub struct DebugLineSequence<'a> {
    pub name: &'a str,
    pub params: &'a [&'a str],
    pub typed_params: &'a [DebugVar<'a>],
    pub locals: &'a [DebugVar<'a>],
    pub has_frame_pointer: bool,
    pub cfi: DebugCfi<'a>,
    /// Inclusive `.text` byte offset, which may precede the first source row.
    pub start_offset: usize,
    /// Rows in strictly increasing address order. May be empty.
    pub rows: &'a [DebugLine<'a>],
    /// Exclusive `.text` byte offset after the last instruction of the sequence.
    pub end_offset: usize,
    pub inline: &'a [DebugInlineRange<'a>],
}

/// The source call site and machine-code ranges of one inlined invocation.
#[derive(Clone, Copy, Debug)]
pub struct DebugInlineRange<'a> {
    pub function: &'a str,
    pub call_file: &'a str,
    pub call_line: u32,
    pub call_column: u32,
    /// Index of the enclosing invocation in the same sequence, before this entry.
    /// `None` denotes a call from the physical function.
    pub parent: Option<usize>,
    /// Sorted, disjoint, half-open byte ranges relative to `.text`.
    pub ranges: &'a [Range<usize>],
}

pub(crate) struct DebugSections {
    line: Vec<u8>,
    info: Vec<u8>,
    ranges: Vec<u8>,
    loc: Vec<u8>,
    frame: Option<Vec<u8>>,
}

impl DebugSections {
    pub(crate) fn sections(&self) -> Vec<(&'static str, &[u8])> {
        let mut out = vec![
            (".debug_line", self.line.as_slice()),
            (".debug_info", self.info.as_slice()),
            (".debug_abbrev", ABBREV),
            (".debug_ranges", self.ranges.as_slice()),
        ];
        if !self.loc.is_empty() {
            out.push((".debug_loc", self.loc.as_slice()));
        }
        if let Some(frame) = &self.frame {
            out.push((".debug_frame", frame.as_slice()));
        }
        out
    }
}

const VERSION: u16 = 4;
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum AddressSize {
    Bits32 = 4,
    Bits64 = 8,
}

impl AddressSize {
    fn write(self, out: &mut Vec<u8>, address: u64) {
        debug_assert!(matches!(self, Self::Bits64) || u32::try_from(address).is_ok());
        out.extend_from_slice(&address.to_le_bytes()[..self as usize]);
    }
}
const DW_LNS_COPY: u8 = 1;
const DW_LNS_ADVANCE_PC: u8 = 2;
const DW_LNS_ADVANCE_LINE: u8 = 3;
const DW_LNS_SET_FILE: u8 = 4;
const DW_LNS_SET_COLUMN: u8 = 5;
const DW_LNE_END_SEQUENCE: u8 = 1;
const DW_LNE_SET_ADDRESS: u8 = 2;

const COMPILE_UNIT: u8 = 1;
const PHYSICAL_FUNCTION: u8 = 2;
const PHYSICAL_WITH_CHILDREN: u8 = 3;
const ABSTRACT_FUNCTION: u8 = 4;
const INLINE_INVOCATION: u8 = 5;
const INLINE_WITH_CHILDREN: u8 = 6;
const FORMAL_PARAMETER: u8 = 7;
const BASE_TYPE: u8 = 8;
const FORMAL_PARAMETER_TYPED: u8 = 9;
const FORMAL_PARAMETER_LOC: u8 = 10;
const LOCAL_VARIABLE: u8 = 11;
const PHYSICAL_NATIVE: u8 = 12;
const PHYSICAL_NATIVE_WITH_CHILDREN: u8 = 13;
const FORMAL_PARAMETER_LOCLIST: u8 = 14;
const LOCAL_VARIABLE_LOCLIST: u8 = 15;
const LOCAL_VARIABLE_TYPED: u8 = 16;
const DW_INL_INLINED: u8 = 1;

// DWARF 4 §7.5.3: abbreviation code, tag, children flag, and attribute/form pairs.
const ABBREV: &[u8] = &[
    COMPILE_UNIT, 0x11, 1, // DW_TAG_compile_unit, DW_CHILDREN_yes
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x10, 0x17, // DW_AT_stmt_list, DW_FORM_sec_offset
    0x11, 0x01, // DW_AT_low_pc, DW_FORM_addr: base for the range lists
    0x55, 0x17, // DW_AT_ranges, DW_FORM_sec_offset
    0, 0, // End of attributes
    PHYSICAL_FUNCTION, 0x2e, 0, // DW_TAG_subprogram, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x11, 0x01, // DW_AT_low_pc, DW_FORM_addr
    0x12, 0x01, // DW_AT_high_pc, DW_FORM_addr
    0, 0,
    PHYSICAL_WITH_CHILDREN, 0x2e, 1, // DW_TAG_subprogram, DW_CHILDREN_yes
    0x03, 0x08,
    0x11, 0x01,
    0x12, 0x01,
    0, 0,
    ABSTRACT_FUNCTION, 0x2e, 0, // DW_TAG_subprogram, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x20, 0x0b, // DW_AT_inline, DW_FORM_data1
    0, 0,
    INLINE_INVOCATION, 0x1d, 0, // DW_TAG_inlined_subroutine, DW_CHILDREN_no
    0x31, 0x13, // DW_AT_abstract_origin, DW_FORM_ref4
    0x55, 0x17, // DW_AT_ranges, DW_FORM_sec_offset
    0x58, 0x0f, // DW_AT_call_file, DW_FORM_udata
    0x59, 0x0f, // DW_AT_call_line, DW_FORM_udata
    0x57, 0x0f, // DW_AT_call_column, DW_FORM_udata
    0, 0,
    INLINE_WITH_CHILDREN, 0x1d, 1, // DW_TAG_inlined_subroutine, DW_CHILDREN_yes
    0x31, 0x13,
    0x55, 0x17,
    0x58, 0x0f,
    0x59, 0x0f,
    0x57, 0x0f,
    0, 0,
    FORMAL_PARAMETER, 0x05, 0, // DW_TAG_formal_parameter, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0, 0,
    BASE_TYPE, 0x24, 0, // DW_TAG_base_type, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x3e, 0x0b, // DW_AT_encoding, DW_FORM_data1
    0x0b, 0x0b, // DW_AT_byte_size, DW_FORM_data1
    0, 0,
    FORMAL_PARAMETER_TYPED, 0x05, 0, // DW_TAG_formal_parameter, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x49, 0x13, // DW_AT_type, DW_FORM_ref4
    0, 0,
    FORMAL_PARAMETER_LOC, 0x05, 0, // DW_TAG_formal_parameter, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x49, 0x13, // DW_AT_type, DW_FORM_ref4
    0x02, 0x18, // DW_AT_location, DW_FORM_exprloc
    0, 0,
    LOCAL_VARIABLE, 0x34, 0, // DW_TAG_variable, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x49, 0x13, // DW_AT_type, DW_FORM_ref4
    0x02, 0x18, // DW_AT_location, DW_FORM_exprloc
    0, 0,
    PHYSICAL_NATIVE, 0x2e, 0, // DW_TAG_subprogram, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x11, 0x01, // DW_AT_low_pc, DW_FORM_addr
    0x12, 0x01, // DW_AT_high_pc, DW_FORM_addr
    0x40, 0x18, // DW_AT_frame_base, DW_FORM_exprloc
    0, 0,
    PHYSICAL_NATIVE_WITH_CHILDREN, 0x2e, 1, // DW_TAG_subprogram, DW_CHILDREN_yes
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x11, 0x01, // DW_AT_low_pc, DW_FORM_addr
    0x12, 0x01, // DW_AT_high_pc, DW_FORM_addr
    0x40, 0x18, // DW_AT_frame_base, DW_FORM_exprloc
    0, 0,
    FORMAL_PARAMETER_LOCLIST, 0x05, 0, // DW_TAG_formal_parameter, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x49, 0x13, // DW_AT_type, DW_FORM_ref4
    0x02, 0x17, // DW_AT_location, DW_FORM_sec_offset (.debug_loc)
    0, 0,
    LOCAL_VARIABLE_LOCLIST, 0x34, 0, // DW_TAG_variable, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x49, 0x13, // DW_AT_type, DW_FORM_ref4
    0x02, 0x17, // DW_AT_location, DW_FORM_sec_offset (.debug_loc)
    0, 0,
    LOCAL_VARIABLE_TYPED, 0x34, 0, // DW_TAG_variable, DW_CHILDREN_no
    0x03, 0x08, // DW_AT_name, DW_FORM_string
    0x49, 0x13, // DW_AT_type, DW_FORM_ref4
    0, 0,
    0, // End of abbreviation table
];

pub(crate) fn encode(
    sequences: &[DebugLineSequence<'_>],
    text_addr: u64,
    text_len: usize,
    instruction_size: u8,
    address_size: AddressSize,
) -> Option<DebugSections> {
    if sequences.is_empty() {
        return None;
    }
    let row_files = sequences.iter().flat_map(|sequence| sequence.rows.iter().map(|row| row.file));
    let call_files = sequences.iter().flat_map(|sequence| sequence.inline.iter().map(|frame| frame.call_file));
    let mut source_files = row_files.chain(call_files).peekable();
    let primary_file = source_files.peek().copied().unwrap_or("");
    let instruction_bytes = usize::from(instruction_size);

    // DWARF 4 §6.2.4. DWARF32 offsets are independent of the address width.
    let mut line = vec![0; 4]; // unit_length
    line.extend_from_slice(&VERSION.to_le_bytes());
    line.extend_from_slice(&[0; 4]); // header_length
    let header_start = line.len();
    line.extend_from_slice(&[instruction_size, 1, 1, 0, 1, 13]);
    // Remaining fixed fields: max operations per instruction, default is_stmt,
    // line base, line range, and opcode base. Only standard/extended opcodes are emitted.
    line.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]); // Standard opcode lengths
    line.push(0); // No include directories; keep source paths exactly as supplied.

    let mut files = BTreeMap::new();
    for file in source_files {
        let next_index = files.len() as u64 + 1;
        files.entry(file).or_insert_with(|| {
            assert!(!file.is_empty(), "empty DWARF source path");
            write_string(&mut line, file);
            line.extend_from_slice(&[0; 3]); // Directory index, timestamp, file size
            next_index
        });
    }
    line.push(0); // End of file entries (numbered from 1 in first-use order).
    write_length(&mut line, header_start - 4);

    // DWARF 4 §6.2.5: start each range with an absolute address and terminate
    // it at the first byte past the range, so gaps never inherit a source row.
    for &DebugLineSequence { start_offset, rows, end_offset, .. } in sequences {
        if start_offset >= end_offset {
            continue;
        }
        assert!(
            end_offset <= text_len
                && start_offset.is_multiple_of(instruction_bytes)
                && end_offset.is_multiple_of(instruction_bytes),
            "invalid DWARF function range"
        );
        let Some(first) = rows.first() else { continue };
        assert!(first.offset >= start_offset, "DWARF row precedes function start");

        line.extend_from_slice(&[0, address_size as u8 + 1, DW_LNE_SET_ADDRESS]);
        address_size.write(&mut line, text_addr + first.offset as u64);
        let mut offset = first.offset;
        let mut file = 1;
        let mut line_no = 1;
        let mut column = 0;
        for (i, row) in rows.iter().enumerate() {
            assert!((i == 0 || row.offset > offset) && row.offset.is_multiple_of(instruction_bytes), "invalid DWARF row offset");
            if row.offset != offset {
                line.push(DW_LNS_ADVANCE_PC);
                uleb128(&mut line, ((row.offset - offset) / instruction_bytes) as u64);
                offset = row.offset;
            }
            let next_file = files[row.file];
            if next_file != file {
                line.push(DW_LNS_SET_FILE);
                uleb128(&mut line, next_file);
                file = next_file;
            }
            if row.line != line_no {
                line.push(DW_LNS_ADVANCE_LINE);
                sleb128(&mut line, i64::from(row.line) - i64::from(line_no));
                line_no = row.line;
            }
            if row.column != column {
                line.push(DW_LNS_SET_COLUMN);
                uleb128(&mut line, u64::from(row.column));
                column = row.column;
            }
            line.push(DW_LNS_COPY);
        }
        assert!(end_offset > offset, "DWARF row outside function range");
        line.push(DW_LNS_ADVANCE_PC);
        uleb128(&mut line, ((end_offset - offset) / instruction_bytes) as u64);
        line.extend_from_slice(&[0, 1, DW_LNE_END_SEQUENCE]);
    }
    write_length(&mut line, 0);

    let (info, ranges, loc) = encode_info(sequences, text_addr, primary_file, &files, address_size);
    let frame = matches!(address_size, AddressSize::Bits64)
        .then(|| encode_frame(sequences, text_addr, instruction_size));
    Some(DebugSections { line, info, ranges, loc, frame })
}

/// DWARF 4 §6.4.1 `.debug_frame` Call Frame Information (CIE + per-function FDEs)
/// for native 64-bit targets (`instruction_size == 1` -> x86-64, `4` -> AArch64).
fn encode_frame(
    sequences: &[DebugLineSequence<'_>],
    text_addr: u64,
    instruction_size: u8,
) -> Vec<u8> {
    const DW_CFA_NOP: u8 = 0x00;
    const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
    const DW_CFA_ADVANCE_LOC2: u8 = 0x03;
    const DW_CFA_ADVANCE_LOC4: u8 = 0x04;
    const DW_CFA_ADVANCE_LOC: u8 = 0x40;
    const DW_CFA_OFFSET: u8 = 0x80;
    const DW_CFA_DEF_CFA: u8 = 0x0c;
    const DW_CFA_DEF_CFA_REGISTER: u8 = 0x0d;
    const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0e;

    fn advance_loc(out: &mut Vec<u8>, delta_units: usize) {
        if delta_units == 0 {
            return;
        }
        if delta_units < 64 {
            out.push(DW_CFA_ADVANCE_LOC | (delta_units as u8));
        } else if delta_units <= u8::MAX as usize {
            out.push(DW_CFA_ADVANCE_LOC1);
            out.push(delta_units as u8);
        } else if delta_units <= u16::MAX as usize {
            out.push(DW_CFA_ADVANCE_LOC2);
            out.extend_from_slice(&(delta_units as u16).to_le_bytes());
        } else {
            out.push(DW_CFA_ADVANCE_LOC4);
            out.extend_from_slice(&(delta_units as u32).to_le_bytes());
        }
    }

    let is_aarch64 = instruction_size == 4;
    let align = usize::from(instruction_size);
    let mut out = Vec::new();

    // 1. Common Information Entry (CIE) at offset 0.
    let cie_start = out.len();
    out.extend_from_slice(&[0u8; 4]); // length (patched below)
    out.extend_from_slice(&0xffff_ffffu32.to_le_bytes()); // DWARF32 .debug_frame CIE_id
    out.push(4); // version = 4
    out.push(0); // empty augmentation string
    out.push(8); // address_size = 8
    out.push(0); // segment_selector_size = 0
    uleb128(&mut out, u64::from(instruction_size)); // code_alignment_factor
    sleb128(&mut out, -8); // data_alignment_factor
    if is_aarch64 {
        uleb128(&mut out, 30); // return_address_register = x30 (LR)
        out.push(DW_CFA_DEF_CFA);
        uleb128(&mut out, 31); // SP
        uleb128(&mut out, 0);  // CFA = SP + 0
    } else {
        uleb128(&mut out, 16); // return_address_register = RIP
        out.push(DW_CFA_DEF_CFA);
        uleb128(&mut out, 7);  // RSP
        uleb128(&mut out, 8);  // CFA = RSP + 8
        out.push(DW_CFA_OFFSET | 16); // RIP saved at CFA - 8
        uleb128(&mut out, 1);
    }
    while (out.len() - cie_start) % 8 != 0 {
        out.push(DW_CFA_NOP);
    }
    write_length(&mut out, cie_start);

    // 2. Frame Description Entry (FDE) per physical function.
    for seq in sequences {
        let range_len = seq.end_offset - seq.start_offset;
        let fde_start = out.len();
        out.extend_from_slice(&[0u8; 4]); // length
        out.extend_from_slice(&0u32.to_le_bytes()); // CIE_pointer = 0
        out.extend_from_slice(&(text_addr + seq.start_offset as u64).to_le_bytes());
        out.extend_from_slice(&(range_len as u64).to_le_bytes());
        let mut cur_off = 0usize;
        let mut cfa_off = if is_aarch64 { 0u64 } else { 8u64 };
        if seq.has_frame_pointer {
            if is_aarch64 && range_len >= 8 {
                // +0: stp x29, x30, [sp, #-16]! ; +4: mov x29, sp
                advance_loc(&mut out, 4 / align);
                cfa_off = 16;
                out.push(DW_CFA_DEF_CFA_OFFSET);
                uleb128(&mut out, 16);
                out.push(DW_CFA_OFFSET | 29); // x29 @ CFA - 16
                uleb128(&mut out, 2);
                out.push(DW_CFA_OFFSET | 30); // x30 @ CFA - 8
                uleb128(&mut out, 1);
                advance_loc(&mut out, 4 / align);
                cur_off = 8;
                out.push(DW_CFA_DEF_CFA_REGISTER);
                uleb128(&mut out, 29); // CFA = x29 + 16
            } else if !is_aarch64 && seq.cfi.fp_set_offset > 4 && range_len >= 1 {
                // Win64 frame-pointer prolog: +0 push rbp (1B), then callee-saved pushes,
                // optional pre-FP alignment pad (`sub rsp, 8`), then `lea rbp, [rsp+fp_bytes]`
                // at `fp_set_offset`. Keep CFA SP-relative until `fp_set_offset`.
                advance_loc(&mut out, 1);
                cur_off = 1;
                cfa_off = 16;
                out.push(DW_CFA_DEF_CFA_OFFSET);
                uleb128(&mut out, 16);
                out.push(DW_CFA_OFFSET | 6); // RBP @ CFA - 16
                uleb128(&mut out, 2);
            } else if !is_aarch64 && range_len >= 4 {
                // SysV: +0: push rbp (1B) ; +1: mov rbp, rsp (3B)
                advance_loc(&mut out, 1);
                cfa_off = 16;
                out.push(DW_CFA_DEF_CFA_OFFSET);
                uleb128(&mut out, 16);
                out.push(DW_CFA_OFFSET | 6); // RBP @ CFA - 16
                uleb128(&mut out, 2);
                advance_loc(&mut out, 3);
                cur_off = 4;
                out.push(DW_CFA_DEF_CFA_REGISTER);
                uleb128(&mut out, 6); // CFA = RBP + 16
            }
        }
        // Emit callee-saved register saves and stack-pointer / deferred-FP adjustments in exact PC order.
        let win64_deferred_fp = !is_aarch64 && seq.has_frame_pointer && seq.cfi.fp_set_offset > 4;
        let mut alloc_emitted = seq.has_frame_pointer || seq.cfi.frame_size == 0;
        let alloc_off = usize::from(seq.cfi.prolog_alloc_offset);
        for &(save_off, dwarf_reg, reg_cfa_off) in seq.cfi.saved_regs {
            let target = usize::from(save_off);
            if !alloc_emitted && alloc_off <= target && alloc_off <= range_len {
                if alloc_off > cur_off && (alloc_off - cur_off).is_multiple_of(align) {
                    advance_loc(&mut out, (alloc_off - cur_off) / align);
                    cur_off = alloc_off;
                }
                cfa_off += u64::from(seq.cfi.frame_size);
                out.push(DW_CFA_DEF_CFA_OFFSET);
                uleb128(&mut out, cfa_off);
                alloc_emitted = true;
            }
            if target > cur_off && target <= range_len && (target - cur_off).is_multiple_of(align) {
                advance_loc(&mut out, (target - cur_off) / align);
                cur_off = target;
            }
            if (!seq.has_frame_pointer || win64_deferred_fp) && !is_aarch64 {
                cfa_off += 8;
                out.push(DW_CFA_DEF_CFA_OFFSET);
                uleb128(&mut out, cfa_off);
            }
            if dwarf_reg < 64 && reg_cfa_off < 0 && (-reg_cfa_off) % 8 == 0 {
                out.push(DW_CFA_OFFSET | dwarf_reg);
                uleb128(&mut out, ((-reg_cfa_off) / 8) as u64);
            }
        }
        if win64_deferred_fp {
            if seq.cfi.pre_fp_alloc > 0 {
                let pre_off = usize::from(seq.cfi.pre_fp_alloc_offset);
                if pre_off > cur_off && pre_off <= range_len {
                    advance_loc(&mut out, pre_off - cur_off);
                    cur_off = pre_off;
                }
                cfa_off += u64::from(seq.cfi.pre_fp_alloc);
                out.push(DW_CFA_DEF_CFA_OFFSET);
                uleb128(&mut out, cfa_off);
            }
            let fp_off = usize::from(seq.cfi.fp_set_offset);
            if fp_off <= range_len {
                if fp_off > cur_off {
                    advance_loc(&mut out, fp_off - cur_off);
                }
                // `lea rbp, [rsp+fp_bytes]` sets RBP = CFA - 16.
                out.push(DW_CFA_DEF_CFA);
                uleb128(&mut out, 6); // RBP
                uleb128(&mut out, 16);
            }
        }
        // For frameless functions where stack allocation occurs after all register saves.
        if !alloc_emitted && alloc_off <= range_len {
            if alloc_off > cur_off && (alloc_off - cur_off).is_multiple_of(align) {
                advance_loc(&mut out, (alloc_off - cur_off) / align);
            }
            cfa_off += u64::from(seq.cfi.frame_size);
            out.push(DW_CFA_DEF_CFA_OFFSET);
            uleb128(&mut out, cfa_off);
        }
        while (out.len() - fde_start) % 8 != 0 {
            out.push(DW_CFA_NOP);
        }
        write_length(&mut out, fde_start);
    }

    out
}

fn encode_info(
    sequences: &[DebugLineSequence<'_>],
    text_addr: u64,
    primary_file: &str,
    files: &BTreeMap<&str, u64>,
    address_size: AddressSize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut ranges = Vec::new();
    let mut loc_sec = Vec::new();
    write_range_list(&mut ranges, address_size, sequences.iter().map(|sequence| sequence.start_offset..sequence.end_offset));

    let mut info = vec![0; 4]; // unit_length
    info.extend_from_slice(&VERSION.to_le_bytes());
    info.extend_from_slice(&[0; 4]); // Abbreviation table offset
    info.extend_from_slice(&[address_size as u8, COMPILE_UNIT]);
    write_string(&mut info, primary_file);
    info.extend_from_slice(&[0; 4]); // Line program at the start of .debug_line
    address_size.write(&mut info, text_addr);
    info.extend_from_slice(&[0; 4]); // CU range list at the start of .debug_ranges

    // Emit referenced DW_TAG_base_type DIEs once per CU.
    let mut type_offsets: BTreeMap<DebugType, [u8; 4]> = BTreeMap::new();
    for seq in sequences {
        for v in seq.typed_params.iter().chain(seq.locals.iter()) {
            type_offsets.entry(v.ty).or_insert_with(|| {
                let offset = dwarf_offset(info.len());
                let (tname, enc, byte_size) = v.ty.meta(address_size as u8);
                info.push(BASE_TYPE);
                write_string(&mut info, tname);
                info.push(enc);
                info.push(byte_size);
                offset
            });
        }
    }

    let mut origins = BTreeMap::new();
    for frame in sequences.iter().flat_map(|sequence| sequence.inline) {
        origins.entry(frame.function).or_insert_with(|| {
            let offset = dwarf_offset(info.len());
            info.push(ABSTRACT_FUNCTION);
            write_string(&mut info, frame.function);
            info.push(DW_INL_INLINED);
            offset
        });
    }

    let is_native = matches!(address_size, AddressSize::Bits64);
    for sequence in sequences {
        let has_children = !sequence.inline.is_empty()
            || !sequence.params.is_empty()
            || !sequence.typed_params.is_empty()
            || !sequence.locals.is_empty();
        let abbrev = match (is_native, has_children) {
            (true, true) => PHYSICAL_NATIVE_WITH_CHILDREN,
            (true, false) => PHYSICAL_NATIVE,
            (false, true) => PHYSICAL_WITH_CHILDREN,
            (false, false) => PHYSICAL_FUNCTION,
        };
        info.push(abbrev);
        write_string(&mut info, sequence.name);
        address_size.write(&mut info, text_addr + sequence.start_offset as u64);
        address_size.write(&mut info, text_addr + sequence.end_offset as u64);
        if is_native {
            // DW_AT_frame_base = DW_OP_call_frame_cfa (0x9c)
            info.extend_from_slice(&[1, 0x9c]);
        }
        if has_children {
            if !sequence.typed_params.is_empty() {
                for var in sequence.typed_params {
                    let ty_ref = type_offsets[&var.ty];
                    match (var.loc, var.live_range) {
                        (DebugLoc::None, _) => {
                            info.push(FORMAL_PARAMETER_TYPED);
                            write_string(&mut info, var.name);
                            info.extend_from_slice(&ty_ref);
                        }
                        (loc, Some((start, end))) if start < end => {
                            let loc_off = write_loc_list(&mut loc_sec, address_size, start, end, loc);
                            info.push(FORMAL_PARAMETER_LOCLIST);
                            write_string(&mut info, var.name);
                            info.extend_from_slice(&ty_ref);
                            info.extend_from_slice(&loc_off.to_le_bytes());
                        }
                        (loc, _) => {
                            info.push(FORMAL_PARAMETER_LOC);
                            write_string(&mut info, var.name);
                            info.extend_from_slice(&ty_ref);
                            write_loc_expr(&mut info, loc);
                        }
                    }
                }
            } else {
                for &param in sequence.params {
                    info.push(FORMAL_PARAMETER);
                    write_string(&mut info, param);
                }
            }
            for var in sequence.locals {
                let ty_ref = type_offsets[&var.ty];
                match (var.loc, var.live_range) {
                    (DebugLoc::None, _) => {
                        info.push(LOCAL_VARIABLE_TYPED);
                        write_string(&mut info, var.name);
                        info.extend_from_slice(&ty_ref);
                    }
                    (loc, Some((start, end))) if start < end => {
                        let loc_off = write_loc_list(&mut loc_sec, address_size, start, end, loc);
                        info.push(LOCAL_VARIABLE_LOCLIST);
                        write_string(&mut info, var.name);
                        info.extend_from_slice(&ty_ref);
                        info.extend_from_slice(&loc_off.to_le_bytes());
                    }
                    (loc, _) => {
                        info.push(LOCAL_VARIABLE);
                        write_string(&mut info, var.name);
                        info.extend_from_slice(&ty_ref);
                        write_loc_expr(&mut info, loc);
                    }
                }
            }
            if !sequence.inline.is_empty() {
                write_inline_dies(&mut info, &mut ranges, sequence.inline, &origins, files, address_size);
            }
            info.push(0); // End of physical function children
        }
    }
    info.push(0); // End of compilation unit children
    write_length(&mut info, 0);
    (info, ranges, loc_sec)
}

fn encode_loc_expr_bytes(loc: DebugLoc) -> Vec<u8> {
    let mut expr = Vec::with_capacity(8);
    match loc {
        DebugLoc::None => {}
        DebugLoc::Reg(r) if r < 32 => {
            expr.push(0x50 + r); // DW_OP_reg0..DW_OP_reg31
        }
        DebugLoc::Reg(r) => {
            expr.push(0x90); // DW_OP_regx
            uleb128(&mut expr, u64::from(r));
        }
        DebugLoc::Fbreg(off) => {
            expr.push(0x91); // DW_OP_fbreg
            sleb128(&mut expr, off);
        }
    }
    expr
}

fn write_loc_list(
    loc_sec: &mut Vec<u8>,
    address_size: AddressSize,
    start: usize,
    end: usize,
    loc: DebugLoc,
) -> u32 {
    let offset = u32::try_from(loc_sec.len()).expect("DWARF .debug_loc fits in u32");
    let expr = encode_loc_expr_bytes(loc);
    address_size.write(loc_sec, start as u64);
    address_size.write(loc_sec, end as u64);
    loc_sec.extend_from_slice(&(expr.len() as u16).to_le_bytes());
    loc_sec.extend_from_slice(&expr);
    // End-of-list entry: (0, 0)
    address_size.write(loc_sec, 0);
    address_size.write(loc_sec, 0);
    offset
}

fn write_loc_expr(out: &mut Vec<u8>, loc: DebugLoc) {
    let expr = encode_loc_expr_bytes(loc);
    uleb128(out, expr.len() as u64);
    out.extend_from_slice(&expr);
}

fn write_inline_dies(
    info: &mut Vec<u8>,
    ranges: &mut Vec<u8>,
    frames: &[DebugInlineRange<'_>],
    origins: &BTreeMap<&str, [u8; 4]>,
    files: &BTreeMap<&str, u64>,
    address_size: AddressSize,
) {
    // Parents precede their children, but children of different parents can
    // be interleaved. Link siblings in input order, then emit in tree order.
    let mut links = vec![(None, None); frames.len()]; // (first child, next sibling)
    let mut first_root = None;
    for (index, frame) in frames.iter().enumerate().rev() {
        let first = match frame.parent {
            Some(parent) => {
                assert!(parent < index, "DWARF inline parent must precede its child");
                &mut links[parent].0
            }
            None => &mut first_root,
        };
        let older_first = first.replace(index);
        links[index].1 = older_first;
    }

    let mut next = first_root;
    while let Some(index) = next {
        let frame = &frames[index];
        let child = links[index].0;
        info.push(if child.is_some() { INLINE_WITH_CHILDREN } else { INLINE_INVOCATION });
        info.extend_from_slice(&origins[frame.function]);
        info.extend_from_slice(&dwarf_offset(ranges.len()));
        uleb128(info, files[frame.call_file]);
        uleb128(info, u64::from(frame.call_line));
        uleb128(info, u64::from(frame.call_column));
        write_range_list(ranges, address_size, frame.ranges.iter().cloned());

        next = child.or_else(|| {
            let mut finished = index;
            loop {
                if let Some(sibling) = links[finished].1 {
                    break Some(sibling);
                }
                let Some(parent) = frames[finished].parent else { break None };
                info.push(0); // End of the inline parent's children
                finished = parent;
            }
        });
    }
}

fn write_range_list(out: &mut Vec<u8>, address_size: AddressSize, ranges: impl IntoIterator<Item = Range<usize>>) {
    // DWARF 4 §2.17.3: addresses are offsets from the CU low PC (.text).
    for range in ranges {
        address_size.write(out, range.start as u64);
        address_size.write(out, range.end as u64);
    }
    out.resize(out.len() + 2 * address_size as usize, 0);
}

fn dwarf_offset(offset: usize) -> [u8; 4] {
    u32::try_from(offset).expect("DWARF32 offset is too large").to_le_bytes()
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    assert!(!value.as_bytes().contains(&0), "NUL in DWARF string");
    out.extend_from_slice(value.as_bytes());
    out.push(0);
}

fn write_length(out: &mut [u8], offset: usize) {
    let end = offset + 4;
    let length = out.len() - end;
    assert!(length < 0xffff_fff0, "DWARF32 contribution is too large");
    out[offset..end].copy_from_slice(&(length as u32).to_le_bytes());
}

fn uleb128(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = value as u8 & 0x7f;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn sleb128(out: &mut Vec<u8>, mut value: i64) {
    loop {
        let byte = value as u8 & 0x7f;
        value >>= 7;
        if (value == 0 && byte & 0x40 == 0) || (value == -1 && byte & 0x40 != 0) {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}
