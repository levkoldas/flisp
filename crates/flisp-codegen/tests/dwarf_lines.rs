use flisp_codegen::elf::{
    DebugCfi, DebugInlineRange, DebugLine, DebugLineSequence, build_elf64_executable_full, verify_elf64,
};
use flisp_common::TargetTriple;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

const MAIN: &str = "/src/main.fl";
const HELPER: &str = "/lib/helper.fl";
const FIRST: [DebugLine<'static>; 3] = [
    DebugLine { offset: 16, file: MAIN, line: 257, column: 129 },
    DebugLine { offset: 148, file: HELPER, line: 4, column: 129 },
    DebugLine { offset: 152, file: MAIN, line: 9, column: 2 },
];
const SECOND: [DebugLine<'static>; 1] = [DebugLine { offset: 192, file: HELPER, line: 1, column: 0 }];
const SEQUENCES: [DebugLineSequence<'static>; 2] = [
    DebugLineSequence { name: "main", params: &["argc", "argv"], typed_params: &[], locals: &[], has_frame_pointer: true, cfi: DebugCfi { frame_size: 0, prolog_alloc_offset: 0, fp_set_offset: 0, pre_fp_alloc: 0, pre_fp_alloc_offset: 0, saved_regs: &[] }, start_offset: 12, rows: &FIRST, end_offset: 160, inline: &[] },
    DebugLineSequence { name: "helper", params: &["x"], typed_params: &[], locals: &[], has_frame_pointer: true, cfi: DebugCfi { frame_size: 0, prolog_alloc_offset: 0, fp_set_offset: 0, pre_fp_alloc: 0, pre_fp_alloc_offset: 0, saved_regs: &[] }, start_offset: 192, rows: &SECOND, end_offset: 200, inline: &[] },
];

const INLINE_ROWS: [DebugLine<'static>; 9] = [
    FIRST[0],
    DebugLine { offset: 20, file: HELPER, line: 20, column: 1 },
    DebugLine { offset: 24, file: HELPER, line: 4, column: 2 },
    DebugLine { offset: 28, file: HELPER, line: 25, column: 3 },
    DebugLine { offset: 32, file: MAIN, line: 9, column: 1 },
    DebugLine { offset: 140, file: HELPER, line: 12, column: 2 },
    DebugLine { offset: 144, file: HELPER, line: 30, column: 3 },
    DebugLine { offset: 148, file: HELPER, line: 5, column: 2 },
    DebugLine { offset: 152, file: MAIN, line: 10, column: 1 },
];
const INLINE_CALLS: [DebugInlineRange<'static>; 3] = [
    DebugInlineRange {
        function: "outer",
        call_file: "/calls/main-caller.fl",
        call_line: 258,
        call_column: 131,
        parent: None,
        ranges: &[20..32, 144..152],
    },
    DebugInlineRange {
        function: "outer",
        call_file: "/calls/main-caller.fl",
        call_line: 300,
        call_column: 2,
        parent: None,
        ranges: &[140..144],
    },
    DebugInlineRange {
        function: "inner",
        call_file: "/calls/outer-caller.fl",
        call_line: 75,
        call_column: 27,
        parent: Some(0),
        ranges: &[24..28, 148..152],
    },
];
const INLINE_SEQUENCES: [DebugLineSequence<'static>; 2] = [
    DebugLineSequence { rows: &INLINE_ROWS, inline: &INLINE_CALLS, ..SEQUENCES[0] },
    SEQUENCES[1],
];

fn image(lines: &[DebugLineSequence<'_>]) -> Vec<u8> {
    build_elf64_executable_full(TargetTriple::LinuxX86_64, &[0x90; 224], b"rodata", &[], &[], &[], lines)
}

fn word(bytes: &[u8], offset: usize) -> usize {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap()) as usize
}

fn qword(bytes: &[u8], offset: usize) -> usize {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()).try_into().unwrap()
}

#[test]
fn dwarf_sections_leave_loaded_segments_unchanged() {
    let stripped = image(&[]);
    let debug = image(&INLINE_SEQUENCES);
    assert_eq!(debug, image(&INLINE_SEQUENCES));
    let plain_info = verify_elf64(&stripped).unwrap();
    let debug_info = verify_elf64(&debug).unwrap();
    assert!(!plain_info.sections.iter().any(|name| name.starts_with(".debug_")));
    assert!(debug_info.sections.iter().any(|name| name == ".debug_ranges"));
    assert_eq!(debug_info.entry_vaddr, plain_info.entry_vaddr);

    let phoff = qword(&debug, 32);
    let phentsize = word(&debug, 54);
    let phend = phoff + usize::from(debug_info.phnum) * phentsize;
    assert_eq!(debug[phoff..phend], stripped[phoff..phend]);
    let mut load_end = 0;
    for header in debug[phoff..phend].chunks_exact(phentsize) {
        let start = qword(header, 8);
        let end = start + qword(header, 32);
        assert_eq!(debug[start..end], stripped[start..end]);
        load_end = load_end.max(end);
    }

    // Inspect the actual section flags and file ranges, not just the names.
    let shoff = qword(&debug, 40);
    let shentsize = word(&debug, 58);
    let shstrtab = shoff + word(&debug, 62) * shentsize;
    let strings = qword(&debug, shstrtab + 24);
    let mut dwarf_count = 0;
    for header in debug[shoff..].chunks_exact(shentsize) {
        let name = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        if debug[strings + name..].starts_with(b".debug_") {
            assert_eq!(qword(header, 8) & 2, 0, "DWARF must not set SHF_ALLOC");
            assert!(qword(header, 24) >= load_end);
            dwarf_count += 1;
        }
    }
    assert!(dwarf_count != 0);
}

#[test]
fn elf_inspection_reports_invalid_ranges_without_slicing_past_the_image() {
    let base = image(&INLINE_SEQUENCES);
    let phoff = qword(&base, 32);
    let phentsize = word(&base, 54);
    let shoff = qword(&base, 40);
    let strhdr = shoff + word(&base, 62) * word(&base, 58);
    let executable = phoff + phentsize;
    let bad_ranges = [
        (32, u64::MAX, "program header table out of bounds"),
        (40, u64::MAX, "section header table out of bounds"),
        (strhdr + 32, u64::MAX, ".shstrtab file range out of bounds"),
        (executable + 32, u64::MAX, "invalid ELF load segment file range"),
        (executable + 48, 3, "invalid ELF load segment alignment"),
        (shoff + 64 + 24, u64::MAX, "ELF section contents out of bounds"),
    ];
    for (field, value, expected) in bad_ranges {
        let mut invalid = base.clone();
        invalid[field..field + 8].copy_from_slice(&value.to_le_bytes());
        assert_eq!(verify_elf64(&invalid).unwrap_err(), expected);
    }
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(test: &str) -> Self {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("flisp-dwarf-{test}-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command_output(command: &mut Command) -> Option<Output> {
    match command.env("LC_ALL", "C").output() {
        Ok(result) => {
            assert!(result.status.success(), "{command:?}: {}", String::from_utf8_lossy(&result.stderr));
            Some(result)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => None,
        Err(err) => panic!("{command:?}: {err}"),
    }
}

#[test]
fn objdump_decodes_files_addresses_and_sequence_ends() {
    let Some(help) = command_output(Command::new("objdump").arg("--help")) else { return };
    if !String::from_utf8_lossy(&help.stdout).contains("decodedline") {
        return;
    }
    let dir = ScratchDir::new("lines");
    let file = dir.0.join("lines.elf");
    let image = image(&SEQUENCES);
    let base = verify_elf64(&image).unwrap().entry_vaddr;
    fs::write(&file, image).unwrap();

    let decoded = command_output(Command::new("objdump").arg("--dwarf=decodedline").arg(&file)).unwrap();
    let decoded = String::from_utf8_lossy(&decoded.stdout);
    let rows: Vec<_> = decoded.lines().filter_map(|row| {
        let mut fields = row.split_whitespace();
        let file = fields.next()?.rsplit(['/', '\\']).next()?;
        let line = fields.next()?;
        let address = u64::from_str_radix(fields.next()?.strip_prefix("0x")?, 16).ok()?;
        Some((file, line, address))
    }).collect();
    assert_eq!(rows, [
        ("main.fl", "257", base + 16),
        ("helper.fl", "4", base + 148),
        ("main.fl", "9", base + 152),
        ("main.fl", "-", base + 160),
        ("helper.fl", "1", base + 192),
        ("helper.fl", "-", base + 200),
    ], "{decoded}");

    // Consumers discovering the line table via the CU must see the range gap.
    let addresses = [16, 159, 160, 192, 200].map(|offset| format!("{:#x}", base + offset));
    if let Some(lookup) = command_output(Command::new("addr2line").arg("-e").arg(file).args(addresses)) {
        let lookup = String::from_utf8_lossy(&lookup.stdout);
        let lines: Vec<_> = lookup.lines().collect();
        assert_eq!(lines.len(), 5, "{lookup}");
        assert!(lines[0].ends_with("/src/main.fl:257"), "{lookup}");
        assert!(lines[1].ends_with("/src/main.fl:9"), "{lookup}");
        assert!(lines[2].starts_with("??:"), "{lookup}");
        assert!(lines[3].ends_with("/lib/helper.fl:1"), "{lookup}");
        assert!(lines[4].starts_with("??:"), "{lookup}");
    }
}

#[test]
fn addr2line_resolves_nested_inline_fragments_and_gaps() {
    let dir = ScratchDir::new("inlines");
    let file = dir.0.join("inlines.elf");
    let image = image(&INLINE_SEQUENCES);
    let base = verify_elf64(&image).unwrap().entry_vaddr;
    fs::write(&file, image).unwrap();

    let cases: &[(u64, &[(&str, &str)])] = &[
        (11, &[("??", "??:")]),
        (12, &[("main", "??:")]), // The physical range starts before any source row.
        (16, &[("main", "/src/main.fl:257")]),
        (20, &[("outer", "/lib/helper.fl:20"), ("main", "/calls/main-caller.fl:258")]),
        (24, &[
            ("inner", "/lib/helper.fl:4"),
            ("outer", "/calls/outer-caller.fl:75"),
            ("main", "/calls/main-caller.fl:258"),
        ]),
        (28, &[("outer", "/lib/helper.fl:25"), ("main", "/calls/main-caller.fl:258")]),
        (32, &[("main", "/src/main.fl:9")]),
        (139, &[("main", "/src/main.fl:9")]),
        (140, &[("outer", "/lib/helper.fl:12"), ("main", "/calls/main-caller.fl:300")]),
        (144, &[("outer", "/lib/helper.fl:30"), ("main", "/calls/main-caller.fl:258")]),
        (148, &[
            ("inner", "/lib/helper.fl:5"),
            ("outer", "/calls/outer-caller.fl:75"),
            ("main", "/calls/main-caller.fl:258"),
        ]),
        (152, &[("main", "/src/main.fl:10")]),
        (160, &[("??", "??:")]),
        (192, &[("helper", "/lib/helper.fl:1")]),
        (200, &[("??", "??:")]),
    ];
    let addresses = cases.iter().map(|(offset, _)| format!("{:#x}", base + offset));
    let Some(lookup) = command_output(Command::new("addr2line").args(["-a", "-i", "-f", "-e"]).arg(file).args(addresses)) else {
        return;
    };
    let lookup = String::from_utf8_lossy(&lookup.stdout);
    let mut lines = lookup.lines();
    for &(offset, frames) in cases {
        let address = lines.next().and_then(|line| line.strip_prefix("0x"))
            .and_then(|hex| u64::from_str_radix(hex, 16).ok());
        assert_eq!(address, Some(base + offset), "{lookup}");
        for &(function, location) in frames {
            assert_eq!(lines.next(), Some(function), "{lookup}");
            let actual = lines.next().unwrap_or("");
            if location == "??:" {
                assert!(actual.starts_with(location), "{lookup}");
            } else {
                assert!(actual.ends_with(location), "{lookup}");
            }
        }
    }
    assert_eq!(lines.next(), None, "{lookup}");
}

#[test]
fn objdump_decodes_formal_parameters_and_debug_frame_cfi() {
    let Some(help) = command_output(Command::new("objdump").arg("--help")) else { return };
    if !String::from_utf8_lossy(&help.stdout).contains("frames") {
        return;
    }
    let dir = ScratchDir::new("params-frames");

    // 1. x86-64 ELF64: DW_TAG_formal_parameter + .debug_frame (RA=16, rbp frame pointer)
    let x86_file = dir.0.join("x86.elf");
    let x86_img = image(&INLINE_SEQUENCES);
    fs::write(&x86_file, &x86_img).unwrap();

    let info = command_output(Command::new("objdump").arg("--dwarf=info").arg(&x86_file)).unwrap();
    let info_text = String::from_utf8_lossy(&info.stdout);
    assert!(info_text.contains("DW_TAG_formal_parameter"), "{info_text}");
    assert!(info_text.contains("argc"), "{info_text}");
    assert!(info_text.contains("argv"), "{info_text}");
    assert!(info_text.contains("DW_AT_name        : x"), "{info_text}");

    let frames = command_output(Command::new("objdump").arg("--dwarf=frames").arg(&x86_file)).unwrap();
    let frames_text = String::from_utf8_lossy(&frames.stdout);
    assert!(frames_text.contains("CIE"), "{frames_text}");
    assert!(frames_text.contains("Return address column: 16"), "{frames_text}");
    assert!(frames_text.contains("DW_CFA_def_cfa_offset: 16"), "{frames_text}");
    assert!(frames_text.contains("DW_CFA_def_cfa_register: r6"), "{frames_text}");

    // 2. AArch64 ELF64: .debug_frame (RA=30, x29 frame pointer)
    let arm_file = dir.0.join("arm64.elf");
    let arm_img = build_elf64_executable_full(
        TargetTriple::LinuxAarch64,
        &[0x1F, 0x20, 0x03, 0xD5].repeat(56),
        b"rodata",
        &[],
        &[],
        &[],
        &SEQUENCES,
    );
    fs::write(&arm_file, &arm_img).unwrap();
    let arm_frames = command_output(Command::new("objdump").arg("--dwarf=frames").arg(&arm_file)).unwrap();
    let arm_frames_text = String::from_utf8_lossy(&arm_frames.stdout);
    assert!(arm_frames_text.contains("CIE"), "{arm_frames_text}");
    assert!(arm_frames_text.contains("Return address column: 30"), "{arm_frames_text}");
    assert!(arm_frames_text.contains("DW_CFA_def_cfa_offset: 16"), "{arm_frames_text}");
    assert!(arm_frames_text.contains("DW_CFA_def_cfa_register: r29"), "{arm_frames_text}");
}

#[test]
fn win64_deferred_fp_cfi_emits_pre_fp_alloc_and_offset_cfa() {
    let Some(help) = command_output(Command::new("objdump").arg("--help")) else { return };
    if !String::from_utf8_lossy(&help.stdout).contains("frames") {
        return;
    }
    let dir = ScratchDir::new("win64-cfi");
    let seq = [DebugLineSequence {
        name: "win64_fn",
        params: &[],
        typed_params: &[],
        locals: &[],
        has_frame_pointer: true,
        cfi: DebugCfi {
            frame_size: 48,
            prolog_alloc_offset: 10,
            fp_set_offset: 14,
            pre_fp_alloc: 32,
            pre_fp_alloc_offset: 6,
            saved_regs: &[(3, 8, -8)],
        },
        start_offset: 12,
        rows: &FIRST,
        end_offset: 160,
        inline: &[],
    }];
    let img = image(&seq);
    let path = dir.0.join("win64_cfi.elf");
    fs::write(&path, &img).unwrap();
    let frames = command_output(Command::new("objdump").arg("--dwarf=frames").arg(&path)).unwrap();
    let text = String::from_utf8_lossy(&frames.stdout);
    assert!(text.contains("DW_CFA_def_cfa_offset: 56"), "expected pre-FP CFA offset 16+8+32=56:\n{text}");
    assert!(text.contains("DW_CFA_def_cfa: r6 (rbp) ofs 16"), "expected deferred rbp CFA rule at fp_set_offset:\n{text}");
}
