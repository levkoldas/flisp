//! Direct PE32+ image construction for runtime-free Win64 code.

use crate::DebugSources;
use crate::dwarf::{self, AddressSize, DebugSections};
use crate::x86_64::{CompiledX86_64, PeUnwindInfo};

const FILE_ALIGNMENT: usize = 0x200;
const SECTION_ALIGNMENT: usize = 0x1000;
pub(crate) const IMAGE_BASE: u64 = 0x1_4000_0000;
pub(crate) const TEXT_RVA: usize = SECTION_ALIGNMENT;
const PE_OFFSET: usize = 0x48;
const OPTIONAL_SIZE: usize = 240;
const SECTION_TABLE: usize = PE_OFFSET + 24 + OPTIONAL_SIZE;
const SECTION_HEADER_SIZE: usize = 40;
const IMAGE_LIMIT: usize = 0x8000_0000;

// The compiled module starts on a 16-byte boundary after the entry stub.
pub(crate) const CODE_OFFSET: usize = 0x20;
const ENTRY_STUB: [u8; 19] = [
    0x48, 0x83, 0xec, 0x28, // sub rsp, 40 (32-byte home area + alignment)
    0xe8, 0, 0, 0, 0, // call rel32 user entry
    0x89, 0xc1, // mov ecx, eax (ExitProcess status)
    0xff, 0x15, 0, 0, 0, 0, // call [rip + disp32] (IAT slot)
    0x0f, 0x0b, // ud2 (ExitProcess does not return)
];

// One IMAGE_IMPORT_DESCRIPTOR followed by a null descriptor, then the PE32+
// lookup and address tables (one 64-bit thunk and one null thunk each).
const IMPORT_DIRECTORY_SIZE: usize = 40;
const ILT_OFFSET: usize = IMPORT_DIRECTORY_SIZE;
const IAT_OFFSET: usize = ILT_OFFSET + 16;
const HINT_NAME_OFFSET: usize = IAT_OFFSET + 16;
const IMPORT_NAME: &[u8] = b"\0\0ExitProcess\0";
const DLL_NAME_OFFSET: usize = align_up(HINT_NAME_OFFSET + IMPORT_NAME.len(), 2);
const DLL_NAME: &[u8] = b"KERNEL32.dll\0";
const IMPORT_SIZE: usize = DLL_NAME_OFFSET + DLL_NAME.len();

const RUNTIME_FUNCTION_SIZE: usize = 12;
// UNWIND_INFO: version 1, four-byte prolog, one code, no frame register;
// at prolog offset 4, UWOP_ALLOC_SMALL with OpInfo=(40-8)/8=4, then padding.
const ENTRY_UNWIND: [u8; 8] = [1, 4, 1, 0, 4, 0x42, 0, 0];
const RELOC_BLOCK_SIZE: usize = 12;

fn push_win64_alloc(codes: &mut Vec<u16>, offset: u8, bytes: u32) {
    if bytes == 0 || bytes % 8 != 0 {
        return;
    }
    if bytes <= 128 {
        let op_info = ((bytes - 8) / 8) as u16;
        // UWOP_ALLOC_SMALL = 2
        codes.push(u16::from(offset) | ((2u16 | (op_info << 4)) << 8));
    } else if bytes <= 512 * 1024 - 8 {
        // UWOP_ALLOC_LARGE = 1, OpInfo = 0, followed by u16 (size / 8)
        codes.push(u16::from(offset) | (1u16 << 8));
        codes.push((bytes / 8) as u16);
    } else {
        // UWOP_ALLOC_LARGE = 1, OpInfo = 1, followed by u32 size
        codes.push(u16::from(offset) | ((1u16 | (1u16 << 4)) << 8));
        codes.push((bytes & 0xFFFF) as u16);
        codes.push((bytes >> 16) as u16);
    }
}

fn encode_win64_unwind_info(u: &PeUnwindInfo) -> Vec<u8> {
    // Win64 UNWIND_CODEs MUST be sorted in descending order of CodeOffset.
    let mut codes: Vec<u16> = Vec::new();
    let fp_set = if u.has_frame_pointer {
        if u.fp_set_offset > 0 { u.fp_set_offset } else if u.prolog_size >= 4 { 4 } else { 0 }
    } else {
        0
    };
    if u.frame_size > 0 && u.frame_size % 8 == 0 {
        push_win64_alloc(&mut codes, u.prolog_size, u.frame_size);
    }
    for &(push_off, reg) in u.saved_regs.iter().rev() {
        if push_off > fp_set {
            // UWOP_PUSH_NONVOL = 0, OpInfo = reg (0..15)
            codes.push(u16::from(push_off) | ((u16::from(reg & 0xF) << 4) << 8));
        }
    }
    if u.has_frame_pointer && fp_set > 0 {
        // UWOP_SET_FPREG = 3 (resets RSP = RBP - 16 * fp_offset before popping saved regs!)
        codes.push(u16::from(fp_set) | (3u16 << 8));
    }
    if u.pre_fp_alloc > 0 && u.pre_fp_alloc_offset > 0 {
        push_win64_alloc(&mut codes, u.pre_fp_alloc_offset, u.pre_fp_alloc);
    }
    for &(push_off, reg) in u.saved_regs.iter().rev() {
        if push_off <= fp_set {
            // UWOP_PUSH_NONVOL = 0, OpInfo = reg (0..15)
            codes.push(u16::from(push_off) | ((u16::from(reg & 0xF) << 4) << 8));
        }
    }
    if u.has_frame_pointer && fp_set > 0 {
        // +0..+1: push rbp -> UWOP_PUSH_NONVOL = 0, OpInfo = 5 (RBP)
        codes.push(1u16 | ((5u16 << 4) << 8));
    }
    let count_of_codes = codes.len().min(255) as u8;
    let frame_reg_and_off = if u.has_frame_pointer {
        5u8 | ((u.fp_offset & 0xF) << 4)
    } else {
        0u8
    };
    let mut out = Vec::with_capacity(4 + codes.len().next_multiple_of(2) * 2);
    out.push(1); // Version 1, flags = 0
    out.push(u.prolog_size);
    out.push(count_of_codes);
    out.push(frame_reg_and_off);
    for &c in codes.iter().take(usize::from(count_of_codes)) {
        out.extend_from_slice(&c.to_le_bytes());
    }
    if out.len() % 4 != 0 {
        out.extend_from_slice(&[0u8; 2]);
    }
    out
}

/// Build the `.pdata` section containing sorted `RUNTIME_FUNCTION` entries for the
/// runtime/entry stub(s) plus every compiled user function, followed by 4-byte-aligned
/// `UNWIND_INFO` descriptors. Returns `(pdata_bytes, runtime_function_directory_size)`.
fn build_pdata_bytes(
    text_rva: usize,
    pdata_rva: usize,
    entry_end: usize,
    user_base: usize,
    runtime_funcs: &[PeUnwindInfo],
    user_funcs: &[PeUnwindInfo],
) -> (Vec<u8>, usize) {
    let mut rt_sorted: Vec<&PeUnwindInfo> = runtime_funcs
        .iter()
        .filter(|u| u.end_offset > u.start_offset && u.end_offset <= user_base)
        .collect();
    rt_sorted.sort_by_key(|u| u.start_offset);

    let mut user_sorted: Vec<&PeUnwindInfo> = user_funcs
        .iter()
        .filter(|u| u.end_offset > u.start_offset && user_base + u.start_offset >= entry_end)
        .collect();
    user_sorted.sort_by_key(|u| u.start_offset);

    let use_rt_list = !rt_sorted.is_empty();
    let rf_count = (if use_rt_list { rt_sorted.len() } else { 1 }) + user_sorted.len();
    let rf_table_size = rf_count * RUNTIME_FUNCTION_SIZE;
    let mut xdata: Vec<u8> = Vec::with_capacity(ENTRY_UNWIND.len() + rf_count * 16);

    let mut rt_xdata_offs = Vec::with_capacity(rt_sorted.len());
    let entry_xdata_off = if use_rt_list {
        for u in &rt_sorted {
            while xdata.len() % 4 != 0 {
                xdata.push(0);
            }
            rt_xdata_offs.push(xdata.len());
            xdata.extend_from_slice(&encode_win64_unwind_info(u));
        }
        0
    } else {
        let off = xdata.len();
        xdata.extend_from_slice(&ENTRY_UNWIND);
        off
    };

    let mut user_xdata_offs = Vec::with_capacity(user_sorted.len());
    for u in &user_sorted {
        while xdata.len() % 4 != 0 {
            xdata.push(0);
        }
        user_xdata_offs.push(xdata.len());
        xdata.extend_from_slice(&encode_win64_unwind_info(u));
    }

    let mut out = vec![0u8; rf_table_size + xdata.len()];
    let mut rf_idx = 0usize;
    if use_rt_list {
        for (u, xoff) in rt_sorted.iter().zip(rt_xdata_offs) {
            let off = rf_idx * RUNTIME_FUNCTION_SIZE;
            put32(&mut out, off, text_rva + u.start_offset);
            put32(&mut out, off + 4, text_rva + u.end_offset);
            put32(&mut out, off + 8, pdata_rva + rf_table_size + xoff);
            rf_idx += 1;
        }
    } else {
        put32(&mut out, 0, text_rva);
        put32(&mut out, 4, text_rva + entry_end);
        put32(&mut out, 8, pdata_rva + rf_table_size + entry_xdata_off);
        rf_idx = 1;
    }
    for (u, xoff) in user_sorted.iter().zip(user_xdata_offs) {
        let off = rf_idx * RUNTIME_FUNCTION_SIZE;
        put32(&mut out, off, text_rva + user_base + u.start_offset);
        put32(&mut out, off + 4, text_rva + user_base + u.end_offset);
        put32(&mut out, off + 8, pdata_rva + rf_table_size + xoff);
        rf_idx += 1;
    }
    out[rf_table_size..].copy_from_slice(&xdata);
    (out, rf_table_size)
}

pub(crate) fn compute_pdata_size(entry_end: usize, user_base: usize, user_funcs: &[PeUnwindInfo]) -> usize {
    compute_pdata_size_with_rt(entry_end, user_base, &[], user_funcs)
}

pub(crate) fn compute_pdata_size_with_rt(
    entry_end: usize,
    user_base: usize,
    runtime_funcs: &[PeUnwindInfo],
    user_funcs: &[PeUnwindInfo],
) -> usize {
    build_pdata_bytes(TEXT_RVA, 0, entry_end, user_base, runtime_funcs, user_funcs).0.len()
}

pub(crate) const ENTRY_STUB_LEN: usize = ENTRY_STUB.len();

/// Package finalized, position-independent x86-64 Win64 machine code as a console executable.
///
/// `entry_code_offset` is relative to `user_code` and must identify a parameterless
/// Win64 function returning an integer in RAX. The process exits with its low
/// 32 bits. The caller must validate that the code has no runtime dependencies,
/// external references, or base fixups. Only the generated entry stub has unwind
/// metadata; this API does not provide exception handling for user code.
///
/// Layout follows the [Microsoft PE format](https://learn.microsoft.com/en-us/windows/win32/debug/pe-format).
pub fn build_pe64_executable(
    user_code: &[u8],
    entry_code_offset: usize,
) -> Result<Vec<u8>, String> {
    build_pe64_executable_with_bss(user_code, entry_code_offset, 0)
}

pub(crate) fn build_pe64_executable_with_bss(
    user_code: &[u8],
    entry_code_offset: usize,
    bss_bytes: usize,
) -> Result<Vec<u8>, String> {
    build_image(user_code, entry_code_offset, bss_bytes, None, &[])
}

pub(crate) fn build_pe64_executable_with_bss_and_debug(
    user_code: &[u8],
    entry_code_offset: usize,
    bss_bytes: usize,
    debug: Option<&DebugSections>,
    user_unwind: &[PeUnwindInfo],
) -> Result<Vec<u8>, String> {
    build_image(user_code, entry_code_offset, bss_bytes, debug, user_unwind)
}

/// Offset of package globals relative to the start of user code, not the image base.
#[cfg(test)]
pub(crate) fn package_bss_offset(user_code_len: usize) -> usize {
    package_bss_offset_with_pdata(user_code_len, RUNTIME_FUNCTION_SIZE + ENTRY_UNWIND.len())
}

/// Offset of package globals relative to the start of user code for an exact `.pdata` size.
pub(crate) fn package_bss_offset_with_pdata(user_code_len: usize, pdata_len: usize) -> usize {
    let mut specs = file_backed_specs(user_code_len);
    specs[2].1 = pdata_len.max(RUNTIME_FUNCTION_SIZE + ENTRY_UNWIND.len());
    specs
        .iter()
        .map(|&(_, size, _)| align_up(size, SECTION_ALIGNMENT))
        .sum::<usize>()
        - CODE_OFFSET
}

fn file_backed_specs(user_code_len: usize) -> [(&'static [u8], usize, usize); 4] {
    [
        (b".text", CODE_OFFSET + user_code_len, 0x6000_0020), // RX, code
        (b".idata", IMPORT_SIZE, 0xc000_0040), // RW, initialized data
        (b".pdata", RUNTIME_FUNCTION_SIZE + ENTRY_UNWIND.len(), 0x4000_0040), // R, initialized data
        (b".reloc", RELOC_BLOCK_SIZE, 0x4200_0040), // R, discardable, initialized data
    ]
}

pub(crate) fn build_pe64_executable_debug(
    compiled: &CompiledX86_64,
    entry_code_offset: usize,
    bss_bytes: usize,
    debug: Option<DebugSources<'_>>,
) -> Result<Vec<u8>, String> {
    let sections = debug.zip(compiled.locations.as_ref()).and_then(|(debug, locations)| {
        locations.with_resolved(CODE_OFFSET, debug, |sequences| {
            dwarf::encode(
                sequences,
                IMAGE_BASE + SECTION_ALIGNMENT as u64,
                CODE_OFFSET + compiled.code.len(),
                1,
                AddressSize::Bits64,
            )
        })
    });
    build_image(&compiled.code, entry_code_offset, bss_bytes, sections.as_ref(), &compiled.unwind_info)
}

fn build_image(
    user_code: &[u8],
    entry_code_offset: usize,
    bss_bytes: usize,
    debug: Option<&DebugSections>,
    user_unwind: &[PeUnwindInfo],
) -> Result<Vec<u8>, String> {
    if entry_code_offset >= user_code.len() {
        return Err("PE entry offset is outside the machine code".into());
    }
    // Bound arithmetic before computing section sizes, then check the final
    // image limit. This also keeps every in-image displacement in rel32 range.
    if user_code.len() >= IMAGE_LIMIT || bss_bytes >= IMAGE_LIMIT {
        return Err("PE32+ image is too large".into());
    }
    let mut specs = file_backed_specs(user_code.len());
    let pdata_len = compute_pdata_size(ENTRY_STUB.len(), CODE_OFFSET, user_unwind);
    specs[2].1 = pdata_len;
    let debug_sections = debug.map(DebugSections::sections).unwrap_or_default();
    let debug_sections = debug_sections.as_slice();
    let mapped_section_count = specs.len() + usize::from(bss_bytes != 0);
    let section_count = mapped_section_count + debug_sections.len();
    let header_size = align_up(SECTION_TABLE + section_count * SECTION_HEADER_SIZE, FILE_ALIGNMENT);
    let mut image_size = SECTION_ALIGNMENT;
    let mut file_size = header_size;
    let sections = specs.map(|(_, size, _)| {
        let section = Section { rva: image_size, raw: file_size, size };
        image_size += align_up(size, SECTION_ALIGNMENT);
        file_size += section.raw_size();
        section
    });
    let bss = Section { rva: image_size, raw: 0, size: bss_bytes };
    image_size = image_size.checked_add(align_up(bss_bytes, SECTION_ALIGNMENT))
        .filter(|&end| end < IMAGE_LIMIT)
        .ok_or("PE32+ image is too large")?;
    let [text, imports, pdata, reloc] = sections;
    let mut file = vec![0; file_size];

    file[..2].copy_from_slice(b"MZ");
    put16(&mut file, 2, PE_OFFSET as u16); // DOS bytes in last page
    put16(&mut file, 4, 1); // DOS pages
    put16(&mut file, 8, 4); // DOS header paragraphs
    put16(&mut file, 0x0a, 0x10); // minimum extra paragraphs for the DOS stack
    put16(&mut file, 0x10, 0x100); // DOS SP
    put16(&mut file, 0x18, 0x40); // DOS relocation table offset (no entries)
    put32(&mut file, 0x3c, PE_OFFSET);
    file[0x40..0x45].copy_from_slice(&[0xb8, 1, 0x4c, 0xcd, 0x21]); // DOS exit(1)
    file[PE_OFFSET..][..4].copy_from_slice(b"PE\0\0");
    let coff = &mut file[PE_OFFSET + 4..][..20];
    put16(coff, 0, 0x8664); // AMD64
    put16(coff, 2, section_count as u16);
    put16(coff, 16, OPTIONAL_SIZE as u16);
    put16(coff, 18, 0x22); // executable, large-address aware

    let optional = &mut file[PE_OFFSET + 24..][..OPTIONAL_SIZE];
    put16(optional, 0, 0x20b); // PE32+
    put32(optional, 4, text.raw_size());
    put32(optional, 8, file_size - header_size - text.raw_size());
    put32(optional, 12, bss_bytes); // size of uninitialized data
    put32(optional, 16, text.rva); // program entry point
    put32(optional, 20, text.rva); // base of code
    put64(optional, 24, IMAGE_BASE);
    put32(optional, 32, SECTION_ALIGNMENT);
    put32(optional, 36, FILE_ALIGNMENT);
    put16(optional, 40, 6); // OS major version
    put16(optional, 48, 6); // subsystem major version
    put32(optional, 56, image_size);
    put32(optional, 60, header_size);
    put16(optional, 68, 3); // Windows console subsystem
    put16(optional, 70, 0x0160); // NX_COMPAT | DYNAMIC_BASE | HIGH_ENTROPY_VA
    put64(optional, 72, 1 << 20); // stack reserve
    put64(optional, 80, 1 << 12); // stack commit
    put64(optional, 88, 1 << 20); // heap reserve
    put64(optional, 96, 1 << 12); // heap commit
    put32(optional, 108, 16); // number of data directories
    let (pdata_bytes, rf_table_size) = build_pdata_bytes(text.rva, pdata.rva, ENTRY_STUB.len(), CODE_OFFSET, &[], user_unwind);
    for (index, rva, size) in [
        (1, imports.rva, IMPORT_DIRECTORY_SIZE),
        (3, pdata.rva, rf_table_size),
        (5, reloc.rva, RELOC_BLOCK_SIZE),
        (12, imports.rva + IAT_OFFSET, 16),
    ] {
        put32(optional, 112 + index * 8, rva);
        put32(optional, 116 + index * 8, size);
    }
    for (index, (section, (name, _, flags))) in sections.into_iter().zip(specs).enumerate() {
        section.write_header(&mut file, index, name, flags);
    }
    if bss_bytes != 0 {
        bss.write_header(&mut file, specs.len(), b".bss", 0xc000_0080); // RW, uninitialized data
    }
    if !debug_sections.is_empty() {
        let image_size = append_debug(&mut file, debug_sections, mapped_section_count, image_size)?;
        put32(&mut file, PE_OFFSET + 24 + 56, image_size);
    }

    let code = text.data(&mut file);
    code[..ENTRY_STUB.len()].copy_from_slice(&ENTRY_STUB);
    put32(code, 5, CODE_OFFSET + entry_code_offset - 9);
    put32(code, 13, imports.rva + IAT_OFFSET - (text.rva + 17));
    code[CODE_OFFSET..].copy_from_slice(user_code);

    let idata = imports.data(&mut file);
    put32(idata, 0, imports.rva + ILT_OFFSET);
    put32(idata, 12, imports.rva + DLL_NAME_OFFSET);
    put32(idata, 16, imports.rva + IAT_OFFSET);
    let hint_name_rva = (imports.rva + HINT_NAME_OFFSET) as u64;
    put64(idata, ILT_OFFSET, hint_name_rva);
    put64(idata, IAT_OFFSET, hint_name_rva);
    idata[HINT_NAME_OFFSET..][..IMPORT_NAME.len()].copy_from_slice(IMPORT_NAME);
    idata[DLL_NAME_OFFSET..].copy_from_slice(DLL_NAME);

    pdata.data(&mut file).copy_from_slice(&pdata_bytes);

    // A block with only ABSOLUTE (ignored) entries makes the image explicitly
    // relocatable without introducing an absolute address into PIC code.
    let reloc = reloc.data(&mut file);
    put32(reloc, 0, text.rva);
    put32(reloc, 4, RELOC_BLOCK_SIZE);
    Ok(file)
}

/// Win32 API functions imported by the embedded standalone Windows runtime.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub(crate) enum WinImport {
    ExitProcess = 0,
    VirtualAlloc = 1,
    GetStdHandle = 2,
    WriteFile = 3,
    ReadFile = 4,
    CreateFileA = 5,
    CloseHandle = 6,
    GetFileSizeEx = 7,
    GetCommandLineA = 8,
    GetEnvironmentVariableA = 9,
    QueryPerformanceCounter = 10,
    QueryPerformanceFrequency = 11,
    GetSystemTimeAsFileTime = 12,
    Sleep = 13,
    DeleteFileA = 14,
    CreateDirectoryA = 15,
    GetFileAttributesA = 16,
    FlushFileBuffers = 17,
    VirtualFree = 18,
    GetCurrentDirectoryA = 19,
    SetEnvironmentVariableA = 20,
    SetFilePointerEx = 21,
    FindFirstFileA = 22,
    FindNextFileA = 23,
    FindClose = 24,
    CreatePipe = 25,
    SetHandleInformation = 26,
    CreateProcessA = 27,
    WaitForSingleObject = 28,
    GetExitCodeProcess = 29,
    GetModuleFileNameA = 30,
    GetFullPathNameA = 31,
    CreateThread = 32,
    VirtualProtect = 33,
    TlsAlloc = 34,
    TlsSetValue = 35,
    RemoveDirectoryA = 36,
    AcquireSRWLockExclusive = 37,
    ReleaseSRWLockExclusive = 38,
    SleepConditionVariableSRW = 39,
    WakeAllConditionVariable = 40,
    BCryptGenRandom = 41,
    WSAStartup = 42,
    Socket = 43,
    Setsockopt = 44,
    Bind = 45,
    Listen = 46,
    Accept = 47,
    Connect = 48,
    Recv = 49,
    Send = 50,
    Closesocket = 51,
    GetAddrInfo = 52,
    FreeAddrInfo = 53,
}

const KERNEL32_IMPORTS: &[&[u8]] = &[
    b"ExitProcess",
    b"VirtualAlloc",
    b"GetStdHandle",
    b"WriteFile",
    b"ReadFile",
    b"CreateFileA",
    b"CloseHandle",
    b"GetFileSizeEx",
    b"GetCommandLineA",
    b"GetEnvironmentVariableA",
    b"QueryPerformanceCounter",
    b"QueryPerformanceFrequency",
    b"GetSystemTimeAsFileTime",
    b"Sleep",
    b"DeleteFileA",
    b"CreateDirectoryA",
    b"GetFileAttributesA",
    b"FlushFileBuffers",
    b"VirtualFree",
    b"GetCurrentDirectoryA",
    b"SetEnvironmentVariableA",
    b"SetFilePointerEx",
    b"FindFirstFileA",
    b"FindNextFileA",
    b"FindClose",
    b"CreatePipe",
    b"SetHandleInformation",
    b"CreateProcessA",
    b"WaitForSingleObject",
    b"GetExitCodeProcess",
    b"GetModuleFileNameA",
    b"GetFullPathNameA",
    b"CreateThread",
    b"VirtualProtect",
    b"TlsAlloc",
    b"TlsSetValue",
    b"RemoveDirectoryA",
    b"AcquireSRWLockExclusive",
    b"ReleaseSRWLockExclusive",
    b"SleepConditionVariableSRW",
    b"WakeAllConditionVariable",
];

const BCRYPT_IMPORTS: &[&[u8]] = &[b"BCryptGenRandom"];
const BCRYPT_DLL_NAME: &[u8] = b"BCRYPT.dll\0";
const WS2_IMPORTS: &[&[u8]] = &[
    b"WSAStartup",
    b"socket",
    b"setsockopt",
    b"bind",
    b"listen",
    b"accept",
    b"connect",
    b"recv",
    b"send",
    b"closesocket",
    b"getaddrinfo",
    b"freeaddrinfo",
];
const WS2_DLL_NAME: &[u8] = b"WS2_32.dll\0";
const TOTAL_WIN_IMPORTS: usize = KERNEL32_IMPORTS.len() + BCRYPT_IMPORTS.len() + WS2_IMPORTS.len();

struct ManagedImportLayout {
    total_size: usize,
    dir_size: usize,
    iat_offset: usize,
    iat_size: usize,
    k32_iat_offset: usize,
    bcrypt_iat_offset: usize,
    ws2_iat_offset: usize,
    k32_ilt_offset: usize,
    bcrypt_ilt_offset: usize,
    ws2_ilt_offset: usize,
    hint_offsets: [usize; TOTAL_WIN_IMPORTS],
    k32_name_offset: usize,
    bcrypt_name_offset: usize,
    ws2_name_offset: usize,
}

fn managed_import_layout() -> ManagedImportLayout {
    // 3 DLL descriptors + 1 null descriptor = 80 bytes (8-byte aligned!).
    let dir_size = 80;
    let iat_offset = 80;
    let k32_slots = KERNEL32_IMPORTS.len() + 1;
    let bcrypt_slots = BCRYPT_IMPORTS.len() + 1;
    let ws2_slots = WS2_IMPORTS.len() + 1;
    let k32_iat_offset = iat_offset;
    let bcrypt_iat_offset = k32_iat_offset + k32_slots * 8;
    let ws2_iat_offset = bcrypt_iat_offset + bcrypt_slots * 8;
    let iat_size = (k32_slots + bcrypt_slots + ws2_slots) * 8;
    let k32_ilt_offset = iat_offset + iat_size;
    let bcrypt_ilt_offset = k32_ilt_offset + k32_slots * 8;
    let ws2_ilt_offset = bcrypt_ilt_offset + bcrypt_slots * 8;
    let mut cursor = ws2_ilt_offset + ws2_slots * 8;
    let mut hint_offsets = [0usize; TOTAL_WIN_IMPORTS];
    let mut idx = 0usize;
    for &name in KERNEL32_IMPORTS.iter().chain(BCRYPT_IMPORTS.iter()).chain(WS2_IMPORTS.iter()) {
        cursor = align_up(cursor, 2);
        hint_offsets[idx] = cursor;
        cursor += 2 + name.len() + 1;
        idx += 1;
    }
    let k32_name_offset = align_up(cursor, 2);
    let bcrypt_name_offset = align_up(k32_name_offset + DLL_NAME.len(), 2);
    let ws2_name_offset = align_up(bcrypt_name_offset + BCRYPT_DLL_NAME.len(), 2);
    let total_size = ws2_name_offset + WS2_DLL_NAME.len();
    ManagedImportLayout {
        total_size,
        dir_size,
        iat_offset,
        iat_size,
        k32_iat_offset,
        bcrypt_iat_offset,
        ws2_iat_offset,
        k32_ilt_offset,
        bcrypt_ilt_offset,
        ws2_ilt_offset,
        hint_offsets,
        k32_name_offset,
        bcrypt_name_offset,
        ws2_name_offset,
    }
}

/// Precomputed section RVAs for a managed PE32+ executable so RIP-relative
/// instructions in `.text` and DIR64 pointers in `.rodata` can be finalized
/// before writing the image.
#[derive(Clone, Debug)]
pub(crate) struct PeManagedLayout {
    pub text_rva: usize,
    pub rodata_rva: usize,
    pub has_rodata: bool,
    pub idata_rva: usize,
    pub pdata_rva: usize,
    pub pdata_size: usize,
    pub reloc_rva: usize,
    pub bss_rva: usize,
    pub bss_size: usize,
    pub reloc_bytes: Vec<u8>,
}

impl PeManagedLayout {
    pub(crate) fn compute(
        code_len: usize,
        rodata_len: usize,
        rodata_dir64_offsets: &[usize],
        bss_size: usize,
        pdata_size: usize,
    ) -> Result<Self, String> {
        if code_len >= IMAGE_LIMIT || rodata_len >= IMAGE_LIMIT || bss_size >= IMAGE_LIMIT {
            return Err("PE32+ image is too large".into());
        }
        let text_rva = TEXT_RVA;
        let has_rodata = rodata_len > 0;
        let rodata_rva = text_rva + align_up(code_len, SECTION_ALIGNMENT);
        let idata_rva = rodata_rva + align_up(rodata_len, SECTION_ALIGNMENT);
        let imp = managed_import_layout();
        let pdata_rva = idata_rva + align_up(imp.total_size, SECTION_ALIGNMENT);
        let pdata_size = pdata_size.max(RUNTIME_FUNCTION_SIZE + ENTRY_UNWIND.len());
        let reloc_rva = pdata_rva + align_up(pdata_size, SECTION_ALIGNMENT);
        let mut dir64_rvas: Vec<usize> = rodata_dir64_offsets.iter().map(|&off| rodata_rva + off).collect();
        dir64_rvas.sort_unstable();
        dir64_rvas.dedup();
        let reloc_bytes = encode_base_relocs(&dir64_rvas, text_rva);
        let bss_rva = reloc_rva + align_up(reloc_bytes.len(), SECTION_ALIGNMENT);
        let end = bss_rva
            .checked_add(align_up(bss_size, SECTION_ALIGNMENT))
            .filter(|&e| e < IMAGE_LIMIT)
            .ok_or("PE32+ image is too large")?;
        let _ = end;
        Ok(Self {
            text_rva,
            rodata_rva,
            has_rodata,
            idata_rva,
            pdata_rva,
            pdata_size,
            reloc_rva,
            bss_rva,
            bss_size,
            reloc_bytes,
        })
    }

    pub(crate) fn iat_slot_rva(&self, import: WinImport) -> usize {
        let imp = managed_import_layout();
        let idx = import as usize;
        let k32_end = KERNEL32_IMPORTS.len();
        let bcrypt_end = k32_end + BCRYPT_IMPORTS.len();
        if idx < k32_end {
            self.idata_rva + imp.k32_iat_offset + idx * 8
        } else if idx < bcrypt_end {
            self.idata_rva + imp.bcrypt_iat_offset + (idx - k32_end) * 8
        } else {
            self.idata_rva + imp.ws2_iat_offset + (idx - bcrypt_end) * 8
        }
    }
}

fn encode_base_relocs(dir64_rvas: &[usize], fallback_page_rva: usize) -> Vec<u8> {
    if dir64_rvas.is_empty() {
        let mut out = vec![0u8; RELOC_BLOCK_SIZE];
        put32(&mut out, 0, fallback_page_rva);
        put32(&mut out, 4, RELOC_BLOCK_SIZE);
        return out;
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < dir64_rvas.len() {
        let page = dir64_rvas[i] & !0xFFF;
        let start = i;
        while i < dir64_rvas.len() && (dir64_rvas[i] & !0xFFF) == page {
            i += 1;
        }
        let count = i - start;
        let padded = (count + 1) & !1;
        let block_size = 8 + padded * 2;
        let base = out.len();
        out.resize(base + block_size, 0);
        put32(&mut out, base, page);
        put32(&mut out, base + 4, block_size);
        for (j, &rva) in dir64_rvas[start..i].iter().enumerate() {
            // IMAGE_REL_BASED_DIR64 = 10
            let entry = (10u16 << 12) | ((rva & 0xFFF) as u16);
            put16(&mut out, base + 8 + j * 2, entry);
        }
    }
    out
}

/// Build a PE32+ executable with embedded runtime code starting at `.text+0`,
/// optional `.rodata`, multi-function Win32 `.idata`, real `.reloc`, and `.bss`.
pub(crate) fn build_pe64_managed_image(
    code: &[u8],
    rodata: &[u8],
    layout: &PeManagedLayout,
    user_base: usize,
    runtime_unwind: &[PeUnwindInfo],
    user_unwind: &[PeUnwindInfo],
    debug: Option<&DebugSections>,
) -> Result<Vec<u8>, String> {
    let imp = managed_import_layout();
    let entry_end = if user_base > 0 { user_base } else { code.len().min(0x40) };
    let (pdata_bytes, rf_table_size) = build_pdata_bytes(
        layout.text_rva,
        layout.pdata_rva,
        entry_end,
        user_base,
        runtime_unwind,
        user_unwind,
    );
    let pdata_size = layout.pdata_size;
    debug_assert!(pdata_bytes.len() <= pdata_size);
    let mut specs: Vec<(&'static [u8], usize, usize)> = Vec::with_capacity(5);
    specs.push((b".text", code.len(), 0x6000_0020));
    if layout.has_rodata {
        specs.push((b".rodata", rodata.len(), 0x4000_0040));
    }
    specs.push((b".idata", imp.total_size, 0xc000_0040));
    specs.push((b".pdata", pdata_size, 0x4000_0040));
    specs.push((b".reloc", layout.reloc_bytes.len(), 0x4200_0040));

    let debug_sections = debug.map(DebugSections::sections).unwrap_or_default();
    let debug_sections = debug_sections.as_slice();
    let mapped_section_count = specs.len() + usize::from(layout.bss_size != 0);
    let section_count = mapped_section_count + debug_sections.len();
    let header_size = align_up(SECTION_TABLE + section_count * SECTION_HEADER_SIZE, FILE_ALIGNMENT);

    let mut image_size = SECTION_ALIGNMENT;
    let mut file_size = header_size;
    let mut sections = Vec::with_capacity(specs.len());
    for &(_, size, _) in &specs {
        let sec = Section { rva: image_size, raw: file_size, size };
        image_size += align_up(size, SECTION_ALIGNMENT);
        file_size += sec.raw_size();
        sections.push(sec);
    }
    let bss = Section { rva: image_size, raw: 0, size: layout.bss_size };
    image_size = image_size
        .checked_add(align_up(layout.bss_size, SECTION_ALIGNMENT))
        .filter(|&end| end < IMAGE_LIMIT)
        .ok_or("PE32+ image is too large")?;

    let text = sections[0];
    let rodata_sec = layout.has_rodata.then(|| sections[1]);
    let idx_base = usize::from(layout.has_rodata) + 1;
    let imports = sections[idx_base];
    let pdata = sections[idx_base + 1];
    let reloc = sections[idx_base + 2];

    debug_assert_eq!(text.rva, layout.text_rva);
    debug_assert_eq!(imports.rva, layout.idata_rva);
    debug_assert_eq!(pdata.rva, layout.pdata_rva);
    debug_assert_eq!(reloc.rva, layout.reloc_rva);
    debug_assert_eq!(bss.rva, layout.bss_rva);

    let mut file = vec![0u8; file_size];
    file[..2].copy_from_slice(b"MZ");
    put16(&mut file, 2, PE_OFFSET as u16);
    put16(&mut file, 4, 1);
    put16(&mut file, 8, 4);
    put16(&mut file, 0x0a, 0x10);
    put16(&mut file, 0x10, 0x100);
    put16(&mut file, 0x18, 0x40);
    put32(&mut file, 0x3c, PE_OFFSET);
    file[0x40..0x45].copy_from_slice(&[0xb8, 1, 0x4c, 0xcd, 0x21]);
    file[PE_OFFSET..][..4].copy_from_slice(b"PE\0\0");

    let coff = &mut file[PE_OFFSET + 4..][..20];
    put16(coff, 0, 0x8664); // AMD64
    put16(coff, 2, section_count as u16);
    put16(coff, 16, OPTIONAL_SIZE as u16);
    put16(coff, 18, 0x22); // executable, large-address aware

    let optional = &mut file[PE_OFFSET + 24..][..OPTIONAL_SIZE];
    put16(optional, 0, 0x20b); // PE32+
    put32(optional, 4, text.raw_size());
    put32(optional, 8, file_size - header_size - text.raw_size());
    put32(optional, 12, layout.bss_size);
    put32(optional, 16, text.rva); // entry point = _start at .text+0
    put32(optional, 20, text.rva);
    put64(optional, 24, IMAGE_BASE);
    put32(optional, 32, SECTION_ALIGNMENT);
    put32(optional, 36, FILE_ALIGNMENT);
    put16(optional, 40, 6);
    put16(optional, 48, 6);
    put32(optional, 56, image_size);
    put32(optional, 60, header_size);
    put16(optional, 68, 3); // console subsystem
    put16(optional, 70, 0x0160); // NX_COMPAT | DYNAMIC_BASE | HIGH_ENTROPY_VA
    put64(optional, 72, 8 << 20); // 8 MiB stack reserve (matches Rust/Linux default for deep recursion)
    put64(optional, 80, 1 << 16); // 64 KiB stack commit
    put64(optional, 88, 1 << 20);
    put64(optional, 96, 1 << 12);
    put32(optional, 108, 16);
    for (index, rva, size) in [
        (1, imports.rva, imp.dir_size),
        (3, pdata.rva, rf_table_size),
        (5, reloc.rva, layout.reloc_bytes.len()),
        (12, imports.rva + imp.iat_offset, imp.iat_size),
    ] {
        put32(optional, 112 + index * 8, rva);
        put32(optional, 116 + index * 8, size);
    }
    for (index, (section, (name, _, flags))) in sections.iter().copied().zip(&specs).enumerate() {
        section.write_header(&mut file, index, name, *flags);
    }
    if layout.bss_size != 0 {
        bss.write_header(&mut file, specs.len(), b".bss", 0xc000_0080);
    }
    if !debug_sections.is_empty() {
        let new_image_size = append_debug(&mut file, debug_sections, mapped_section_count, image_size)?;
        put32(&mut file, PE_OFFSET + 24 + 56, new_image_size);
    }

    text.data(&mut file).copy_from_slice(code);
    if let Some(ro_sec) = rodata_sec {
        ro_sec.data(&mut file).copy_from_slice(rodata);
    }

    let idata = imports.data(&mut file);
    // Descriptor 0: KERNEL32.dll
    put32(idata, 0, imports.rva + imp.k32_ilt_offset);
    put32(idata, 12, imports.rva + imp.k32_name_offset);
    put32(idata, 16, imports.rva + imp.k32_iat_offset);
    // Descriptor 1: BCRYPT.dll
    put32(idata, 20, imports.rva + imp.bcrypt_ilt_offset);
    put32(idata, 32, imports.rva + imp.bcrypt_name_offset);
    put32(idata, 36, imports.rva + imp.bcrypt_iat_offset);
    // Descriptor 2: WS2_32.dll
    put32(idata, 40, imports.rva + imp.ws2_ilt_offset);
    put32(idata, 52, imports.rva + imp.ws2_name_offset);
    put32(idata, 56, imports.rva + imp.ws2_iat_offset);
    // Descriptor 3: null terminator (already zero)

    for (i, &name) in KERNEL32_IMPORTS.iter().enumerate() {
        let hint_off = imp.hint_offsets[i];
        let hint_rva = (imports.rva + hint_off) as u64;
        put64(idata, imp.k32_ilt_offset + i * 8, hint_rva);
        put64(idata, imp.k32_iat_offset + i * 8, hint_rva);
        idata[hint_off + 2..hint_off + 2 + name.len()].copy_from_slice(name);
    }
    let k32_len = KERNEL32_IMPORTS.len();
    for (i, &name) in BCRYPT_IMPORTS.iter().enumerate() {
        let hint_off = imp.hint_offsets[k32_len + i];
        let hint_rva = (imports.rva + hint_off) as u64;
        put64(idata, imp.bcrypt_ilt_offset + i * 8, hint_rva);
        put64(idata, imp.bcrypt_iat_offset + i * 8, hint_rva);
        idata[hint_off + 2..hint_off + 2 + name.len()].copy_from_slice(name);
    }
    let ws2_base = k32_len + BCRYPT_IMPORTS.len();
    for (i, &name) in WS2_IMPORTS.iter().enumerate() {
        let hint_off = imp.hint_offsets[ws2_base + i];
        let hint_rva = (imports.rva + hint_off) as u64;
        put64(idata, imp.ws2_ilt_offset + i * 8, hint_rva);
        put64(idata, imp.ws2_iat_offset + i * 8, hint_rva);
        idata[hint_off + 2..hint_off + 2 + name.len()].copy_from_slice(name);
    }
    idata[imp.k32_name_offset..imp.k32_name_offset + DLL_NAME.len()].copy_from_slice(DLL_NAME);
    idata[imp.bcrypt_name_offset..imp.bcrypt_name_offset + BCRYPT_DLL_NAME.len()].copy_from_slice(BCRYPT_DLL_NAME);
    idata[imp.ws2_name_offset..imp.ws2_name_offset + WS2_DLL_NAME.len()].copy_from_slice(WS2_DLL_NAME);

    pdata.data(&mut file)[..pdata_bytes.len()].copy_from_slice(&pdata_bytes);

    reloc.data(&mut file).copy_from_slice(&layout.reloc_bytes);
    Ok(file)
}

// PE images with long section names use GNU BFD's extension to Microsoft
// COFF (§4): /<decimal offset> into a string table after the zero symbols.
// Windows requires each raw section to have a valid in-image RVA. Reserve
// these trailing ranges without read, write or execute permissions so only
// file readers can access the discardable DWARF contents.
fn append_debug(
    file: &mut Vec<u8>,
    sections: &[(&str, &[u8])],
    first_index: usize,
    mut rva: usize,
) -> Result<usize, String> {
    let strings_size = 4 + sections.iter().map(|(name, _)| name.len() + 1).sum::<usize>();
    let mut raw = file.len();
    let mut name_offset = 4;
    for (index, &(name, bytes)) in sections.iter().enumerate() {
        let section = Section { rva, raw, size: bytes.len() };
        rva = rva.checked_add(align_up(bytes.len(), SECTION_ALIGNMENT))
            .filter(|&end| end < IMAGE_LIMIT)
            .ok_or("PE32+ image is too large")?;
        raw = raw.checked_add(section.raw_size())
            .filter(|&end| end <= u32::MAX as usize - strings_size)
            .ok_or("PE debug data is too large")?;
        let name_ref = format!("/{name_offset}");
        section.write_header(file, first_index + index, name_ref.as_bytes(), 0x0200_0040);
        file.resize(raw, 0);
        section.data(file).copy_from_slice(bytes);
        name_offset += name.len() + 1;
    }
    put32(file, PE_OFFSET + 12, raw); // PointerToSymbolTable; NumberOfSymbols remains zero.
    file.extend_from_slice(&(strings_size as u32).to_le_bytes());
    for &(name, _) in sections {
        file.extend_from_slice(name.as_bytes());
        file.push(0);
    }
    Ok(rva)
}

#[derive(Clone, Copy)]
struct Section {
    rva: usize,
    // Zero for an uninitialized section with no bytes in the file.
    raw: usize,
    size: usize,
}

impl Section {
    fn write_header(self, file: &mut [u8], index: usize, name: &[u8], flags: usize) {
        let header = &mut file[SECTION_TABLE + index * SECTION_HEADER_SIZE..][..SECTION_HEADER_SIZE];
        header[..name.len()].copy_from_slice(name);
        put32(header, 8, self.size);
        put32(header, 12, self.rva);
        put32(header, 16, self.raw_size());
        put32(header, 20, self.raw);
        put32(header, 36, flags);
    }

    fn raw_size(self) -> usize {
        if self.raw == 0 { 0 } else { align_up(self.size, FILE_ALIGNMENT) }
    }

    fn data(self, file: &mut [u8]) -> &mut [u8] {
        &mut file[self.raw..][..self.size]
    }
}

const fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}

fn put16(out: &mut [u8], offset: usize, value: u16) {
    out[offset..][..2].copy_from_slice(&value.to_le_bytes());
}

fn put32(out: &mut [u8], offset: usize, value: usize) {
    out[offset..][..4].copy_from_slice(&(value as u32).to_le_bytes());
}

fn put64(out: &mut [u8], offset: usize, value: u64) {
    out[offset..][..8].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_bss_has_no_file_storage_and_reserves_rw_non_executable_pages() {
        let code = vec![0xc3; SECTION_ALIGNMENT]; // crosses the first .text page after adding the stub
        let plain = build_pe64_executable(&code, 0).unwrap();
        let bss_bytes = SECTION_ALIGNMENT + 8;
        let image = build_pe64_executable_with_bss(&code, 0, bss_bytes).unwrap();
        let word = |bytes: &[u8], off: usize| u16::from_le_bytes(bytes[off..][..2].try_into().unwrap());
        let dword = |bytes: &[u8], off: usize| u32::from_le_bytes(bytes[off..][..4].try_into().unwrap()) as usize;
        let pe = dword(&image, 0x3c);
        let optional = &image[pe + 24..][..word(&image, pe + 20) as usize];
        let count = word(&image, pe + 6) as usize;
        let headers = &image[pe + 24 + optional.len()..][..count * 40];
        let text = headers.chunks_exact(40).find(|header| header.starts_with(b".text\0")).unwrap();
        let bss = headers.chunks_exact(40).find(|header| header.starts_with(b".bss\0")).unwrap();
        let bss_rva = dword(bss, 12);

        let plain_headers_size = dword(&plain, dword(&plain, 0x3c) + 24 + 60);
        assert_eq!(image.len() - dword(optional, 60), plain.len() - plain_headers_size);
        assert_eq!(dword(optional, 12), bss_bytes);
        assert_eq!(dword(bss, 8), bss_bytes);
        assert_eq!(bss_rva % SECTION_ALIGNMENT, 0);
        assert_eq!(bss_rva - (dword(text, 12) + CODE_OFFSET), package_bss_offset(code.len()));
        assert_eq!(dword(bss, 16), 0); // raw size
        assert_eq!(dword(bss, 20), 0); // raw pointer
        assert_eq!(dword(bss, 36), 0xc000_0080);
        assert_eq!(dword(optional, 56), bss_rva + 2 * SECTION_ALIGNMENT);
        for header in headers.chunks_exact(40).filter(|header| !header.starts_with(b".bss\0")) {
            assert!(dword(header, 12) + dword(header, 8) <= bss_rva);
        }
        assert!(build_pe64_executable_with_bss(&code, 0, IMAGE_LIMIT - SECTION_ALIGNMENT).is_err());
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn package_bss_is_zeroed_and_writable_on_windows() {
        use std::{fs, process::Command, time::{SystemTime, UNIX_EPOCH}};

        let mut code = [
            0x48, 0x8d, 0x15, 0, 0, 0, 0, // lea rdx, [rip + disp32]
            0x8b, 0x02,                   // mov eax, [rdx]
            0x85, 0xc0,                   // test eax, eax
            0x75, 0x09,                   // jne not_zero
            0xc7, 0x02, 0x67, 0x45, 0x23, 0x01, // mov dword [rdx], 0x01234567
            0x8b, 0x02,                   // mov eax, [rdx]
            0xc3,                         // ret
            0x31, 0xc0,                   // not_zero: xor eax, eax
            0xc3,                         // ret
        ];
        // Exercise the tail of a multi-page .bss.
        let offset = package_bss_offset(code.len()) + SECTION_ALIGNMENT;
        put32(&mut code, 3, offset - 7);
        let image = build_pe64_executable_with_bss(&code, 0, SECTION_ALIGNMENT + 4).unwrap();
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("flisp-pe-bss-{}-{nonce}.exe", std::process::id()));
        fs::write(&path, image).unwrap();
        let status = Command::new(&path).status();
        fs::remove_file(path).unwrap();
        assert_eq!(status.unwrap().code(), Some(0x0123_4567));
    }
}
