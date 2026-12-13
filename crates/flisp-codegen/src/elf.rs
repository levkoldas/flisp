use crate::dwarf;
pub use crate::dwarf::{
    DebugCfi, DebugInlineRange, DebugLine, DebugLineSequence, DebugLoc, DebugType, DebugVar,
};
use flisp_common::TargetTriple;
use flisp_ir::{StackMapEntry, TypeDescriptor};

pub const BASE_VADDR: u64 = 0x0040_0000;
pub const PAGE_SIZE: u64 = 0x1000;
pub(crate) const LINK_START_BYTES: u32 = 16;
// Reserve the runtime's zero-filled state below all file-backed segments.
// Code and read-only data can grow without aliasing fixed-address runtime state.
pub const BSS_SIZE: u64 = 256 * 1024;
pub(crate) const BSS_VADDR: u64 = BASE_VADDR - BSS_SIZE;

#[derive(Clone, Debug)]
pub struct Elf64Info {
    pub machine: u16,
    pub entry_vaddr: u64,
    pub phnum: u16,
    pub shnum: u16,
    pub sections: Vec<String>,
    pub has_flisp_meta: bool,
    pub has_flisp_roots: bool,
    pub has_flisp_desc: bool,
}

/// Emit a genuine, standalone little-endian **ELF64** executable for `x86_64-unknown-linux-gnu`
/// or `aarch64-unknown-linux-gnu` (Section 7.3) with:
/// - Valid ELF64 header (`EM_X86_64 = 62` or `EM_AARCH64 = 183`)
/// - `PT_LOAD` executable `.text` segment (starting with Linux `_start` stub calling `main` + `exit_group`)
/// - `PT_LOAD` read-only `.flisp.meta`, `.flisp.desc`, `.flisp.roots` metadata segment
/// - Complete Section Header Table + `.shstrtab`!
pub fn build_elf64_executable(
    target: TargetTriple,
    user_code: &[u8],
    entry_code_offset: usize,
    descriptors: &[TypeDescriptor],
    stack_maps: &[StackMapEntry],
    meta_bytes: &[u8],
) -> Vec<u8> {
    build_elf64_executable_with_bss(
        target, user_code, entry_code_offset, descriptors, stack_maps, meta_bytes, 0, &[],
    )
}

/// Virtual address of package globals, independent of read-only metadata size.
pub(crate) fn package_bss_address(user_code_len: usize) -> u64 {
    BASE_VADDR + package_ro_file_offset(user_code_len) as u64
}

fn package_ro_file_offset(user_code_len: usize) -> usize {
    align_up(PAGE_SIZE as usize + LINK_START_BYTES as usize + user_code_len, PAGE_SIZE as usize)
}

pub(crate) fn build_elf64_executable_with_bss(
    target: TargetTriple,
    user_code: &[u8],
    entry_code_offset: usize,
    descriptors: &[TypeDescriptor],
    stack_maps: &[StackMapEntry],
    meta_bytes: &[u8],
    bss_bytes: usize,
    debug_lines: &[DebugLineSequence<'_>],
) -> Vec<u8> {
    // Build Linux `_start` entry stub that calls `main` (at `stub_len + entry_code_offset`)
    // and exits via Linux `exit_group` syscall (x86_64: nr=231, rdi=rax; aarch64: x8=94, x0=x0, svc #0)!
    let mut text = Vec::new();
    let e_machine = match target {
        TargetTriple::LinuxX86_64 => {
            // Stub (16 bytes):
            // 0..5:  call rel32 (main)
            // 5..8:  mov rdi, rax      (48 89 C7)
            // 8..13: mov eax, 231      (B8 E7 00 00 00)  ; SYS_exit_group
            // 13..15: syscall          (0F 05)
            // 15:    hlt               (F4)
            let rel = (entry_code_offset + LINK_START_BYTES as usize - 5) as i32;
            text.push(0xE8);
            text.extend_from_slice(&rel.to_le_bytes());
            text.extend_from_slice(&[0x48, 0x89, 0xC7]);
            text.extend_from_slice(&[0xB8, 0xE7, 0x00, 0x00, 0x00]);
            text.extend_from_slice(&[0x0F, 0x05, 0xF4]);
            62 // EM_X86_64
        }
        TargetTriple::LinuxAarch64 => {
            // Stub (16 bytes = 4 instructions):
            // 0: bl (4 + entry_code_offset/4)
            // 4: movz x8, #94  ; SYS_exit_group on AArch64 Linux
            // 8: svc #0
            // 12: brk #0
            let delta_words = ((entry_code_offset + LINK_START_BYTES as usize) / 4) as u32;
            let bl_inst = 0x9400_0000 | (delta_words & 0x03FF_FFFF);
            let mov_x8_94 = 0xD280_0BC8u32; // movz x8, #94
            let svc_0 = 0xD400_0001u32;
            let brk_0 = 0xD420_0000u32;
            for w in [bl_inst, mov_x8_94, svc_0, brk_0] {
                text.extend_from_slice(&w.to_le_bytes());
            }
            183 // EM_AARCH64
        }
        _ => unreachable!("ELF64 executable requires a Linux target"),
    };
    text.extend_from_slice(user_code);

    // Encode `.flisp.desc` section
    let mut desc_bytes = Vec::new();
    desc_bytes.extend_from_slice(&(descriptors.len() as u32).to_le_bytes());
    for d in descriptors {
        d.write_native_metadata(&mut desc_bytes);
    }

    // Encode `.flisp.roots` section
    let mut roots_bytes = Vec::new();
    roots_bytes.extend_from_slice(&(stack_maps.len() as u32).to_le_bytes());
    for sm in stack_maps {
        roots_bytes.extend_from_slice(&sm.pc_offset.to_le_bytes());
        roots_bytes.extend_from_slice(&(sm.live_ref_slots.len() as u32).to_le_bytes());
        for &s in &sm.live_ref_slots {
            roots_bytes.extend_from_slice(&s.to_le_bytes());
        }
        roots_bytes.extend_from_slice(&(sm.live_ref_regs.len() as u32).to_le_bytes());
        roots_bytes.extend_from_slice(&sm.live_ref_regs);
    }

    let full_meta = encode_meta(meta_bytes);

    // Build `.shstrtab`
    let mut shstrtab = vec![0u8];
    let mut add_shname = |name: &str| -> u32 {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(name.as_bytes());
        shstrtab.push(0);
        off
    };
    let sh_text = add_shname(".text");
    let sh_desc = add_shname(".flisp.desc");
    let sh_roots = add_shname(".flisp.roots");
    let sh_meta = add_shname(".flisp.meta");
    let sh_bss = (bss_bytes != 0).then(|| add_shname(".bss"));
    let sh_strtab = add_shname(".shstrtab");

    // Layout:
    // 0x0000: ELF64 Header and 2 or 3 Program Headers
    // 0x1000: .text (PT_LOAD RX)
    // Next file page: .flisp.desc + .flisp.roots + .flisp.meta (PT_LOAD R)
    // With .bss, only their virtual addresses move past the new RW mapping.
    // After metadata in the file: .shstrtab + Section Header Table
    let text_file_off = PAGE_SIZE as usize;
    let text_vaddr = BASE_VADDR + PAGE_SIZE;

    let ro_file_off = package_ro_file_offset(user_code.len());
    let bss_vaddr = BASE_VADDR + ro_file_off as u64;
    let ro_vaddr = bss_vaddr + align_up(bss_bytes, PAGE_SIZE as usize) as u64;

    let desc_off = ro_file_off;
    let desc_vaddr = ro_vaddr;
    let roots_off = align_up(desc_off + desc_bytes.len(), 8);
    let roots_vaddr = ro_vaddr + (roots_off - ro_file_off) as u64;
    let meta_off = align_up(roots_off + roots_bytes.len(), 8);
    let meta_vaddr = ro_vaddr + (meta_off - ro_file_off) as u64;
    let ro_end = meta_off + full_meta.len();
    let ro_size = ro_end - ro_file_off;

    let code_alignment = if target == TargetTriple::LinuxAarch64 { 4 } else { 1 };
    let debug = dwarf::encode(debug_lines, text_vaddr, text.len(), code_alignment, dwarf::AddressSize::Bits64);
    let mut debug_end = ro_end;
    let debug_sections = debug.as_ref().map(|debug| {
        debug.sections().into_iter().map(|(name, data)| {
            let offset = debug_end;
            debug_end += data.len();
            (add_shname(name), data, offset)
        }).collect::<Vec<_>>()
    });
    let shstrtab_off = align_up(debug_end, 8);
    let shdr_off = align_up(shstrtab_off + shstrtab.len(), 8);
    let phnum = 3 + u16::from(sh_bss.is_some()); // PT_LOADs + PT_GNU_STACK (NX)
    let debug_start = 5 + usize::from(sh_bss.is_some());
    let shstrtab_index = debug_start + debug_sections.as_ref().map_or(0, |s| s.len());
    let shnum = shstrtab_index + 1;
    let total_size = shdr_off + shnum * 64;

    let mut img = vec![0u8; total_size];

    // 1. Write ELF64 Header (64 bytes)
    img[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB (little-endian)
    img[6] = 1; // EV_CURRENT
    img[7] = 0; // ELFOSABI_NONE (System V Linux)
    write_u16(&mut img, 16, 2); // ET_EXEC
    write_u16(&mut img, 18, e_machine);
    write_u32(&mut img, 20, 1); // e_version
    write_u64(&mut img, 24, text_vaddr); // e_entry -> _start
    write_u64(&mut img, 32, 64); // e_phoff
    write_u64(&mut img, 40, shdr_off as u64); // e_shoff
    write_u32(&mut img, 48, 0); // e_flags
    write_u16(&mut img, 52, 64); // e_ehsize
    write_u16(&mut img, 54, 56); // e_phentsize
    write_u16(&mut img, 56, phnum); // e_phnum
    write_u16(&mut img, 58, 64); // e_shentsize
    write_u16(&mut img, 60, shnum as u16); // e_shnum
    write_u16(&mut img, 62, shstrtab_index as u16); // e_shstrndx

    // 2. Write Program Headers (56 bytes each, at offset 64)
    // PHDR 0: PT_LOAD RX for .text
    write_phdr(
        &mut img,
        64,
        1,        // PT_LOAD
        5,        // PF_R | PF_X
        text_file_off as u64,
        text_vaddr,
        text.len() as u64,
        text.len() as u64,
        PAGE_SIZE,
    );
    // The System V gABI requires PT_LOAD headers in ascending virtual address order.
    // A zero p_filesz makes the entire RW segment loader-zeroed.
    let mut ro_phdr_off = 64 + 56;
    if sh_bss.is_some() {
        write_phdr(
            &mut img,
            ro_phdr_off,
            1, // PT_LOAD
            6, // PF_R | PF_W
            ro_file_off as u64,
            bss_vaddr,
            0,
            bss_bytes as u64,
            PAGE_SIZE,
        );
        ro_phdr_off += 56;
    }
    // PT_LOAD R for metadata/descriptors/roots
    write_phdr(
        &mut img,
        ro_phdr_off,
        1, // PT_LOAD
        4, // PF_R
        ro_file_off as u64,
        ro_vaddr,
        ro_size as u64,
        ro_size as u64,
        PAGE_SIZE,
    );
    // PT_GNU_STACK (non-executable stack: PF_R | PF_W)
    write_phdr(&mut img, ro_phdr_off + 56, 0x6474_e551, 6, 0, 0, 0, 0, 16);

    // 3. Copy section payloads
    img[text_file_off..text_file_off + text.len()].copy_from_slice(&text);
    img[desc_off..desc_off + desc_bytes.len()].copy_from_slice(&desc_bytes);
    img[roots_off..roots_off + roots_bytes.len()].copy_from_slice(&roots_bytes);
    img[meta_off..meta_off + full_meta.len()].copy_from_slice(&full_meta);
    img[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(&shstrtab);

    // 4. Write Section Headers (64 bytes each, at `shdr_off`)
    // Section 0: SHT_NULL (already zeroed)
    // Section 1: .text
    write_shdr(&mut img, shdr_off + 64, sh_text, 1, 6, text_vaddr, text_file_off as u64, text.len() as u64, 16);
    // Section 2: .flisp.desc
    write_shdr(&mut img, shdr_off + 128, sh_desc, 1, 2, desc_vaddr, desc_off as u64, desc_bytes.len() as u64, 8);
    // Section 3: .flisp.roots
    write_shdr(&mut img, shdr_off + 192, sh_roots, 1, 2, roots_vaddr, roots_off as u64, roots_bytes.len() as u64, 8);
    // Section 4: .flisp.meta
    write_shdr(&mut img, shdr_off + 256, sh_meta, 1, 2, meta_vaddr, meta_off as u64, full_meta.len() as u64, 8);
    if let Some(name) = sh_bss {
        write_shdr(
            &mut img, shdr_off + 320, name, 8 /* SHT_NOBITS */, 3 /* ALLOC | WRITE */,
            bss_vaddr, ro_file_off as u64, bss_bytes as u64, PAGE_SIZE,
        );
    }
    if let Some(sections) = debug_sections {
        for (idx, (name, data, offset)) in sections.into_iter().enumerate() {
            img[offset..offset + data.len()].copy_from_slice(data);
            write_shdr(&mut img, shdr_off + (debug_start + idx) * 64, name, 1, 0, 0, offset as u64, data.len() as u64, 1);
        }
    }
    write_shdr(
        &mut img, shdr_off + shstrtab_index * 64, sh_strtab, 3, 0, 0, shstrtab_off as u64,
        shstrtab.len() as u64, 1,
    );

    img
}

/// Emit a complete standalone static Linux **ELF64** executable with:
/// - `PT_LOAD` RX `.text` (embedded Linux syscall runtime + user machine code starting at `e_entry = 0x0040_1000`)
/// - `PT_LOAD` R `.rodata` (constant strings) + `.flisp.desc` + `.flisp.roots` + `.flisp.meta`
/// - `PT_LOAD` RW `.bss` (256 KiB zero-initialized runtime state below `.text`).
///
/// Resolved debug functions, line rows, and inline ranges use byte offsets from the
/// start of `full_text`, including any runtime prefix. Function ranges must not overlap
/// and offsets must be instruction-aligned. Pass an empty slice to omit debug sections.
pub fn build_elf64_executable_full(
    target: TargetTriple,
    full_text: &[u8],
    rodata: &[u8],
    descriptors: &[TypeDescriptor],
    stack_maps: &[StackMapEntry],
    meta_bytes: &[u8],
    debug_lines: &[DebugLineSequence<'_>],
) -> Vec<u8> {
    let (e_machine, instruction_size) = match target {
        TargetTriple::LinuxX86_64 => (62, 1), // EM_X86_64
        TargetTriple::LinuxAarch64 => (183, 4), // EM_AARCH64
        _ => unreachable!("ELF64 executable requires a Linux target"),
    };

    // Encode `.flisp.desc`
    let mut desc_bytes = Vec::new();
    desc_bytes.extend_from_slice(&(descriptors.len() as u32).to_le_bytes());
    for d in descriptors {
        d.write_native_metadata(&mut desc_bytes);
    }

    // Encode `.flisp.roots`
    let mut roots_bytes = Vec::new();
    roots_bytes.extend_from_slice(&(stack_maps.len() as u32).to_le_bytes());
    for sm in stack_maps {
        roots_bytes.extend_from_slice(&sm.pc_offset.to_le_bytes());
        roots_bytes.extend_from_slice(&(sm.live_ref_slots.len() as u32).to_le_bytes());
        for &s in &sm.live_ref_slots {
            roots_bytes.extend_from_slice(&s.to_le_bytes());
        }
        roots_bytes.extend_from_slice(&(sm.live_ref_regs.len() as u32).to_le_bytes());
        roots_bytes.extend_from_slice(&sm.live_ref_regs);
    }

    let full_meta = encode_meta(meta_bytes);

    // Keep the standard section indices whether or not DWARF sections follow them.
    let mut shstrtab = vec![0u8];
    let mut add_shname = |name: &str| -> u32 {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(name.as_bytes());
        shstrtab.push(0);
        off
    };
    let sh_text = add_shname(".text");
    let sh_rodata = add_shname(".rodata");
    let sh_desc = add_shname(".flisp.desc");
    let sh_roots = add_shname(".flisp.roots");
    let sh_meta = add_shname(".flisp.meta");
    let sh_bss = add_shname(".bss");
    let sh_strtab = add_shname(".shstrtab");

    let text_file_off = PAGE_SIZE as usize;
    let text_vaddr = BASE_VADDR + PAGE_SIZE;

    let ro_file_off = align_up(text_file_off + full_text.len(), PAGE_SIZE as usize);
    let ro_vaddr = BASE_VADDR + ro_file_off as u64;

    let rodata_off = ro_file_off;
    let rodata_vaddr = ro_vaddr;
    let desc_off = align_up(rodata_off + rodata.len(), 8);
    let desc_vaddr = BASE_VADDR + desc_off as u64;
    let roots_off = align_up(desc_off + desc_bytes.len(), 8);
    let roots_vaddr = BASE_VADDR + roots_off as u64;
    let meta_off = align_up(roots_off + roots_bytes.len(), 8);
    let meta_vaddr = BASE_VADDR + meta_off as u64;
    let ro_end = meta_off + full_meta.len();
    let ro_size = ro_end - ro_file_off;

    let debug = dwarf::encode(debug_lines, text_vaddr, full_text.len(), instruction_size, dwarf::AddressSize::Bits64);
    let mut debug_end = ro_end;
    let debug_sections = debug.as_ref().map(|dwarf| {
        dwarf.sections().into_iter().map(|(name, contents)| {
            let section = (add_shname(name), debug_end, contents);
            debug_end += contents.len();
            section
        }).collect::<Vec<_>>()
    });

    let shstrtab_off = align_up(debug_end, 8);
    let shdr_off = align_up(shstrtab_off + shstrtab.len(), 8);
    let shstrtab_index = 7;
    let num_sh = shstrtab_index + 1 + debug_sections.as_ref().map_or(0, |sections| sections.len());
    let total_size = shdr_off + num_sh * 64;

    let mut img = vec![0u8; total_size];

    // 1. ELF64 Header (64B)
    img[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1; // EV_CURRENT
    img[7] = 0; // ELFOSABI_NONE
    write_u16(&mut img, 16, 2); // ET_EXEC
    write_u16(&mut img, 18, e_machine);
    write_u32(&mut img, 20, 1);
    write_u64(&mut img, 24, text_vaddr); // e_entry -> _start
    write_u64(&mut img, 32, 64); // e_phoff
    write_u64(&mut img, 40, shdr_off as u64); // e_shoff
    write_u32(&mut img, 48, 0);
    write_u16(&mut img, 52, 64);
    write_u16(&mut img, 54, 56);
    write_u16(&mut img, 56, 4); // 3 PT_LOAD (.bss RW, .text RX, .rodata+meta R) + PT_GNU_STACK (RW NX)
    write_u16(&mut img, 58, 64);
    write_u16(&mut img, 60, num_sh as u16);
    write_u16(&mut img, 62, shstrtab_index as u16);

    // PT_LOAD segments are ordered by virtual address.
    // https://gabi.xinuos.com/v42/elf/07-pheader.html
    // PHDR 0: PT_LOAD RW (.bss, with no file payload).
    write_phdr(&mut img, 64, 1, 6, 0, BSS_VADDR, 0, BSS_SIZE, PAGE_SIZE);
    // PHDR 1: PT_LOAD RX (.text)
    write_phdr(
        &mut img,
        64 + 56,
        1,
        5, // PF_R | PF_X
        text_file_off as u64,
        text_vaddr,
        full_text.len() as u64,
        full_text.len() as u64,
        PAGE_SIZE,
    );
    // PHDR 2: PT_LOAD R (.rodata + .flisp.*)
    write_phdr(
        &mut img,
        64 + 112,
        1,
        4, // PF_R
        ro_file_off as u64,
        ro_vaddr,
        ro_size as u64,
        ro_size as u64,
        PAGE_SIZE,
    );
    // PHDR 3: PT_GNU_STACK (non-executable stack: PF_R | PF_W)
    write_phdr(&mut img, 64 + 168, 0x6474_e551, 6, 0, 0, 0, 0, 16);

    // 3. Copy payloads
    img[text_file_off..text_file_off + full_text.len()].copy_from_slice(full_text);
    img[rodata_off..rodata_off + rodata.len()].copy_from_slice(rodata);
    img[desc_off..desc_off + desc_bytes.len()].copy_from_slice(&desc_bytes);
    img[roots_off..roots_off + roots_bytes.len()].copy_from_slice(&roots_bytes);
    img[meta_off..meta_off + full_meta.len()].copy_from_slice(&full_meta);
    img[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(&shstrtab);

    // 4. Section Headers
    write_shdr(&mut img, shdr_off + 64, sh_text, 1, 6, text_vaddr, text_file_off as u64, full_text.len() as u64, 16);
    write_shdr(&mut img, shdr_off + 128, sh_rodata, 1, 2, rodata_vaddr, rodata_off as u64, rodata.len() as u64, 8);
    write_shdr(&mut img, shdr_off + 192, sh_desc, 1, 2, desc_vaddr, desc_off as u64, desc_bytes.len() as u64, 8);
    write_shdr(&mut img, shdr_off + 256, sh_roots, 1, 2, roots_vaddr, roots_off as u64, roots_bytes.len() as u64, 8);
    write_shdr(&mut img, shdr_off + 320, sh_meta, 1, 2, meta_vaddr, meta_off as u64, full_meta.len() as u64, 8);
    write_shdr(&mut img, shdr_off + 384, sh_bss, 8 /* SHT_NOBITS */, 3 /* ALLOC|WRITE */, BSS_VADDR, 0, BSS_SIZE, 16);
    write_shdr(&mut img, shdr_off + shstrtab_index * 64, sh_strtab, 3, 0, 0, shstrtab_off as u64, shstrtab.len() as u64, 1);
    if let Some(sections) = debug_sections {
        for (i, (name, off, contents)) in sections.into_iter().enumerate() {
            img[off..off + contents.len()].copy_from_slice(contents);
            let index = shstrtab_index + 1 + i;
            write_shdr(&mut img, shdr_off + index * 64, name, 1, 0, 0, off as u64, contents.len() as u64, 1);
        }
    }

    img
}

fn encode_meta(payload: &[u8]) -> Vec<u8> {
    let mut meta = Vec::with_capacity(b"FLISP_ELF".len() + payload.len());
    meta.extend_from_slice(b"FLISP_ELF");
    meta.extend_from_slice(payload);
    meta
}

/// Structural ELF64 verifier confirming magic, class, endianness, arch, PT_LOAD entry, and Flisp sections.
pub fn verify_elf64(bytes: &[u8]) -> Result<Elf64Info, String> {
    if bytes.len() < 64 {
        return Err("ELF image shorter than 64 bytes".into());
    }
    if &bytes[0..4] != b"\x7FELF" {
        return Err("invalid ELF magic".into());
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err("expected 64-bit little-endian ELF".into());
    }
    let e_type = read_u16(bytes, 16);
    if e_type != 2 {
        return Err(format!("expected ET_EXEC (2), got {e_type}"));
    }
    let machine = read_u16(bytes, 18);
    if machine != 62 && machine != 183 {
        return Err(format!("unexpected ELF machine {machine}"));
    }
    let entry_vaddr = read_u64(bytes, 24);
    let phoff = read_u64(bytes, 32);
    let shoff = read_u64(bytes, 40);
    let phnum = read_u16(bytes, 56);
    let shnum = read_u16(bytes, 60);
    let shstrndx = read_u16(bytes, 62) as usize;
    if read_u16(bytes, 52) != 64 || read_u16(bytes, 54) != 56 || read_u16(bytes, 58) != 64 {
        return Err("invalid ELF64 header sizes".into());
    }
    let phdrs = file_range(bytes, phoff, u64::from(phnum) * 56).ok_or("program header table out of bounds")?;
    let shdrs = file_range(bytes, shoff, u64::from(shnum) * 64).ok_or("section header table out of bounds")?;

    // Verify entry_vaddr falls inside an executable PT_LOAD segment
    let mut entry_in_exec_seg = false;
    let mut previous_load_end = 0;
    for phdr in phdrs.chunks_exact(56) {
        if read_u32(phdr, 0) != 1 { continue; }
        let flags = read_u32(phdr, 4);
        let file_off = read_u64(phdr, 8);
        let vaddr = read_u64(phdr, 16);
        let file_size = read_u64(phdr, 32);
        let mem_size = read_u64(phdr, 40);
        let align = read_u64(phdr, 48);
        if file_size > mem_size || file_range(bytes, file_off, file_size).is_none() {
            return Err("invalid ELF load segment file range".into());
        }
        if align > 1 && (!align.is_power_of_two() || file_off % align != vaddr % align) {
            return Err("invalid ELF load segment alignment".into());
        }
        let end = vaddr.checked_add(mem_size).ok_or("ELF load segment address overflow")?;
        if vaddr < previous_load_end {
            return Err("ELF load segments overlap or are out of virtual address order".into());
        }
        previous_load_end = end;
        if flags & 1 != 0 && entry_vaddr >= vaddr && entry_vaddr - vaddr < file_size {
            entry_in_exec_seg = true;
        }
    }
    if !entry_in_exec_seg {
        return Err("ELF entry point not inside executable PT_LOAD segment".into());
    }

    // Read section names via .shstrtab
    let str_header = shdrs.chunks_exact(64).nth(shstrndx).ok_or(".shstrtab section index out of bounds")?;
    if read_u32(str_header, 4) != 3 {
        return Err("ELF section names must refer to a string table".into());
    }
    let strtab = file_range(bytes, read_u64(str_header, 24), read_u64(str_header, 32))
        .ok_or(".shstrtab file range out of bounds")?;
    if strtab.first() != Some(&0) || strtab.last() != Some(&0) {
        return Err("invalid ELF section name string table".into());
    }

    let mut sections = Vec::with_capacity(usize::from(shnum).saturating_sub(1));
    for shdr in shdrs.chunks_exact(64) {
        let kind = read_u32(shdr, 4);
        if kind != 0 && kind != 8 && file_range(bytes, read_u64(shdr, 24), read_u64(shdr, 32)).is_none() {
            return Err("ELF section contents out of bounds".into());
        }
        let name = strtab.get(read_u32(shdr, 0) as usize..)
            .filter(|bytes| !bytes.is_empty()).ok_or("ELF section name out of bounds")?;
        let end = name.iter().position(|&byte| byte == 0).unwrap();
        if end != 0 {
            sections.push(String::from_utf8_lossy(&name[..end]).into_owned());
        }
    }

    let has_flisp_meta = sections.iter().any(|s| s == ".flisp.meta");
    let has_flisp_roots = sections.iter().any(|s| s == ".flisp.roots");
    let has_flisp_desc = sections.iter().any(|s| s == ".flisp.desc");

    Ok(Elf64Info {
        machine,
        entry_vaddr,
        phnum,
        shnum,
        sections,
        has_flisp_meta,
        has_flisp_roots,
        has_flisp_desc,
    })
}

fn file_range(bytes: &[u8], start: u64, size: u64) -> Option<&[u8]> {
    let end = usize::try_from(start.checked_add(size)?).ok()?;
    bytes.get(usize::try_from(start).ok()?..end)
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn write_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn write_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn write_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

#[allow(clippy::too_many_arguments)]
fn write_phdr(
    b: &mut [u8],
    off: usize,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    write_u32(b, off, p_type);
    write_u32(b, off + 4, p_flags);
    write_u64(b, off + 8, p_offset);
    write_u64(b, off + 16, p_vaddr);
    write_u64(b, off + 24, p_vaddr); // p_paddr
    write_u64(b, off + 32, p_filesz);
    write_u64(b, off + 40, p_memsz);
    write_u64(b, off + 48, p_align);
}

#[allow(clippy::too_many_arguments)]
fn write_shdr(
    b: &mut [u8],
    off: usize,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_addralign: u64,
) {
    write_u32(b, off, sh_name);
    write_u32(b, off + 4, sh_type);
    write_u64(b, off + 8, sh_flags);
    write_u64(b, off + 16, sh_addr);
    write_u64(b, off + 24, sh_offset);
    write_u64(b, off + 32, sh_size);
    write_u64(b, off + 48, sh_addralign);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_bss_maps_separately_from_code_and_metadata_with_no_file_storage() {
        let user_code = vec![0; PAGE_SIZE as usize - LINK_START_BYTES as usize + 4];
        let metadata = vec![0x6d; PAGE_SIZE as usize + 7];
        for target in [TargetTriple::LinuxX86_64, TargetTriple::LinuxAarch64] {
            let mut file_size = None;
            for bss_bytes in [8, PAGE_SIZE as usize + 8] {
                let image = build_elf64_executable_with_bss(target, &user_code, 0, &[], &[], &metadata, bss_bytes, &[]);
                if let Some(previous) = file_size.replace(image.len()) {
                    assert_eq!(image.len(), previous, "growing .bss must not grow the file");
                }
                let info = verify_elf64(&image).unwrap();
                assert_eq!(info.phnum, 4);
                let phoff = read_u64(&image, 32) as usize;
                let gnu_stack = &image[phoff + 3 * 56..][..56];
                assert_eq!(read_u32(gnu_stack, 0), 0x6474_e551); // PT_GNU_STACK
                assert_eq!(read_u32(gnu_stack, 4), 6); // PF_R | PF_W (NX)
                let loads = &image[phoff..][..3 * 56];
                let mut previous_end = 0;
                for (phdr, flags) in loads.chunks_exact(56).zip([5, 6, 4]) {
                    let offset = read_u64(phdr, 8);
                    let address = read_u64(phdr, 16);
                    let file_size = read_u64(phdr, 32);
                    let memory_size = read_u64(phdr, 40);
                    assert_eq!(read_u32(phdr, 0), 1); // PT_LOAD
                    assert_eq!(read_u32(phdr, 4), flags);
                    assert_eq!(offset % PAGE_SIZE, address % PAGE_SIZE);
                    assert!(address >= previous_end);
                    previous_end = address + memory_size.div_ceil(PAGE_SIZE) * PAGE_SIZE;
                    if flags == 6 {
                        assert_eq!(address, package_bss_address(user_code.len()));
                        assert_eq!(file_size, 0);
                        assert_eq!(memory_size, bss_bytes as u64);
                    } else {
                        assert_eq!(memory_size, file_size);
                        assert!(offset + file_size <= image.len() as u64);
                    }
                }

                let shoff = read_u64(&image, 40) as usize;
                let sections = image[shoff..].chunks_exact(64).skip(1).zip(&info.sections);
                let ro = &loads[2 * 56..];
                let ro_offset = read_u64(ro, 8);
                let ro_address = read_u64(ro, 16);
                for (section, name) in sections {
                    let address = read_u64(section, 16);
                    let file_offset = read_u64(section, 24);
                    let size = read_u64(section, 32);
                    if name == ".bss" {
                        assert_eq!(read_u32(section, 4), 8); // SHT_NOBITS
                        assert_eq!(read_u64(section, 8), 3); // SHF_ALLOC | SHF_WRITE
                        assert_eq!(address, package_bss_address(user_code.len()));
                        assert_eq!(size, bss_bytes as u64);
                    } else if name.starts_with(".flisp.") {
                        assert_eq!(address, ro_address + (file_offset - ro_offset));
                        assert!(file_offset + size <= ro_offset + read_u64(ro, 32));
                        if name == ".flisp.meta" {
                            let payload = &image[file_offset as usize..][..size as usize];
                            assert_eq!(payload.strip_prefix(b"FLISP_ELF").unwrap(), metadata);
                        }
                    }
                }
                assert!(info.sections.iter().any(|name| name == ".bss"));
            }
        }
    }
}
