use flisp_codegen::linux_rt::build_standalone_windows_pe;
use flisp_codegen::{CallingConv, DebugSources, X86_64Codegen, build_pe64_executable};
use flisp_common::{EffectSet, OriginId, OriginTable, SourceMap, Span};
use flisp_ir::{
    BasicBlock, BindingId, BlockId, EntryConvention, FuncId, InstOp, IntWidth, SsaConst,
    SsaFunction, SsaInst, SsaModule, Terminator, Type, ValueId,
};
use std::{fs, io::ErrorKind, path::PathBuf, process::Command, time::{SystemTime, UNIX_EPOCH}};

const STATUS: i32 = 0x0123_4567;

fn module(origin: OriginId) -> SsaModule {
    let ty = Type::Int(IntWidth::I64);
    SsaModule {
        name: "native-pe".into(),
        descriptors: vec![],
        functions: vec![SsaFunction {
            id: FuncId(0),
            binding_id: BindingId(0),
            name: "main".into(),
            params: vec![],
            param_names: vec![],
            ret_ty: ty.clone(),
            effects: EffectSet::PURE,
            entry_conv: EntryConvention::TypedNative,
            blocks: vec![BasicBlock {
                id: BlockId(0),
                params: vec![],
                insts: vec![SsaInst {
                    result: ValueId(0),
                    ty,
                    op: InstOp::Const(SsaConst::Int((1 << 32) | i64::from(STATUS), IntWidth::I64)),
                    effect: EffectSet::PURE,
                    origin,
                }],
                term: Terminator::Return(ValueId(0)),
            }],
            next_value: 1,
            is_exported: true,
            is_closure_fn: false,
            optional_payload_params: vec![],
            vectorizable_loops: vec![],
            vector_idioms: vec![],
        }],
        entry_func: Some(FuncId(0)),
        init_func: None,
    }
}

fn generated_image() -> Vec<u8> {
    let compiled = X86_64Codegen::new(CallingConv::Win64).compile_module(&module(OriginId::DUMMY));
    // Put the entry on a later page to exercise nonzero offsets and section alignment.
    let mut code = vec![0xcc; 0x1000];
    code.extend_from_slice(&compiled.code);
    build_pe64_executable(&code, 0x1000 + compiled.func_id_offsets[&FuncId(0)]).unwrap()
}

fn word(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..][..2].try_into().unwrap())
}

fn dword(bytes: &[u8], offset: usize) -> usize {
    u32::from_le_bytes(bytes[offset..][..4].try_into().unwrap()) as usize
}

#[test]
fn pe_directories_resolve_to_mapped_code_and_imports() {
    let image = generated_image();
    assert_eq!(&image[..2], b"MZ");
    let pe = dword(&image, 0x3c);
    assert_eq!(&image[pe..][..4], b"PE\0\0");
    assert_eq!(word(&image, pe + 4), 0x8664);
    let count = usize::from(word(&image, pe + 6));
    let opt_size = usize::from(word(&image, pe + 20));
    let opt = &image[pe + 24..][..opt_size];
    assert_eq!(word(opt, 0), 0x20b);
    assert_eq!(word(opt, 68), 3);
    assert_eq!(word(opt, 70) & 0x160, 0x160); // ASLR, high entropy and NX
    assert_eq!(word(&image, pe + 22) & 1, 0); // relocations not stripped
    let headers_end = pe + 24 + opt_size + count * 40;
    assert!(headers_end <= dword(opt, 60));
    let sections: Vec<_> = image[pe + 24 + opt_size..headers_end].chunks_exact(40).collect();
    let resolve = |rva: usize, size: usize| {
        sections.iter().find_map(|section| {
            let delta = rva.checked_sub(dword(section, 12))?;
            if delta + size > dword(section, 8) || delta + size > dword(section, 16) {
                return None;
            }
            let start = dword(section, 20) + delta;
            Some(&image[start..start + size])
        }).expect("directory or code points outside the mapped file data")
    };
    let directory = |index: usize| {
        assert!(index < dword(opt, 108));
        let rva = dword(opt, 112 + index * 8);
        let size = dword(opt, 116 + index * 8);
        (rva, resolve(rva, size))
    };
    let (iat_rva, iat) = directory(12);
    let (_, imports) = directory(1);
    assert_eq!(resolve(dword(imports, 12), 13), b"KERNEL32.dll\0");
    assert_eq!(dword(imports, 16), iat_rva);
    assert_eq!(&imports[20..], &[0; 20]);
    assert_eq!(iat, resolve(dword(imports, 0), 16));
    assert_eq!(resolve(dword(iat, 0) + 2, 12), b"ExitProcess\0");
    assert_eq!(&iat[4..], &[0; 12]);

    let entry = dword(opt, 16);
    let stub = resolve(entry, 19);
    let user_entry = entry + 9 + dword(stub, 5);
    assert!(user_entry >= entry + 0x1000);
    assert_ne!(resolve(user_entry, 1), &[0xcc]);
    assert_eq!(entry + 17 + dword(stub, 13), iat_rva);
    let (_, unwind_table) = directory(3);
    assert_eq!(dword(unwind_table, 0), entry);
    assert_eq!(dword(unwind_table, 4), entry + stub.len());
    let unwind_info = resolve(dword(unwind_table, 8), 8);
    assert_eq!(unwind_info[0], 1);
    assert_eq!(unwind_info[4], unwind_info[1]);
    assert_eq!(unwind_info[5] & 0xf, 2); // UWOP_ALLOC_SMALL
    assert_eq!((unwind_info[5] >> 4) * 8 + 8, stub[3]);
    let (_, reloc) = directory(5);
    assert_eq!(dword(reloc, 4), reloc.len());
    assert!(reloc[8..].chunks_exact(2).all(|entry| word(entry, 0) >> 12 == 0));
}

#[test]
fn pe_rejects_an_entry_past_the_end_of_code() {
    assert!(build_pe64_executable(&[0xc3], 1).is_err());
    assert!(build_pe64_executable(&[], 0).is_err());
}

fn debug_images() -> [Vec<u8>; 2] {
    let mut sources = SourceMap::new();
    let caller = sources.add_file("caller.fl", "\n\n(inlined)");
    let callee = sources.add_file("callee.fl", "\n42");
    let mut origins = OriginTable::new();
    let call = origins.push_source(Span::new(caller, 2, 11));
    let body = origins.push_source(Span::new(callee, 1, 3));
    let frame = origins.push_inline_frame("inlined".into(), call);
    let body = origins.push_inlined(body, frame);
    let module = module(body);
    let syms = flisp_common::SymbolInterner::new();
    [None, Some(DebugSources { sources: &sources, origins: &origins })]
        .map(|debug| build_standalone_windows_pe(&module, &[], &syms, debug).unwrap())
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new() -> Self {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("flisp-pe-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn output(command: &mut Command) -> Option<String> {
    match command.env("LC_ALL", "C").output() {
        Ok(result) => {
            assert!(result.status.success(), "{command:?}: {}", String::from_utf8_lossy(&result.stderr));
            Some(String::from_utf8(result.stdout).unwrap())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => None,
        Err(err) => panic!("{command:?}: {err}"),
    }
}

#[test]
fn pe_debug_resolves_source_and_inline_call_without_changing_loaded_code() {
    let [plain, debug] = debug_images();
    let pe = dword(&plain, 0x3c);
    let opt = pe + 24;
    let table = opt + usize::from(word(&plain, pe + 20));
    let count = usize::from(word(&plain, pe + 6));
    assert_eq!(dword(&plain, pe + 12), 0);
    let first_debug_rva = dword(&plain, opt + 56);
    let debug_count = usize::from(word(&debug, pe + 6));
    assert_eq!(debug_count - count, 6); // .debug_line, .debug_info, .debug_abbrev, .debug_ranges, .debug_loc, .debug_frame
    for index in count..debug_count {
        let header = table + 40 * index;
        assert!(dword(&debug, header + 12) >= first_debug_rva);
        assert_eq!(dword(&debug, header + 36) & 0xe200_0000, 0x0200_0000);
    }
    assert_eq!(dword(&plain, opt + 8), dword(&debug, opt + 8));
    for index in 0..count {
        let header = table + 40 * index;
        let size = dword(&plain, header + 16);
        let plain_raw = dword(&plain, header + 20);
        let debug_raw = dword(&debug, header + 20);
        assert_eq!(&plain[header..header + 20], &debug[header..header + 20]);
        assert_eq!(&plain[plain_raw..][..size], &debug[debug_raw..][..size]);
    }

    let dir = ScratchDir::new();
    let plain_path = dir.0.join("plain.exe");
    let debug_path = dir.0.join("debug.exe");
    fs::write(&plain_path, &plain).unwrap();
    fs::write(&debug_path, &debug).unwrap();
    // Find an address inside the constant's emitted movabs in the actual PE text.
    let raw = dword(&plain, table + 20);
    let immediate = ((1_i64 << 32) | i64::from(STATUS)).to_le_bytes();
    let pc = plain[raw..][..dword(&plain, table + 8)].windows(immediate.len())
        .position(|bytes| bytes == immediate).unwrap();
    let base = u64::from_le_bytes(plain[opt + 24..][..8].try_into().unwrap());
    let address = format!("{:#x}", base + (dword(&plain, table + 12) + pc) as u64);
    if let Some(lookup) = output(Command::new("addr2line").args(["-i", "-f", "-e"]).arg(&debug_path).arg(&address)) {
        let lines: Vec<_> = lookup.lines().collect();
        assert_eq!(lines.len(), 4, "{lookup}");
        assert_eq!(lines[0], "inlined");
        assert!(lines[1].ends_with("callee.fl:2"), "{lookup}");
        assert_eq!(lines[2], "main");
        assert!(lines[3].ends_with("caller.fl:3"), "{lookup}");
        let plain_lookup = output(Command::new("addr2line").arg("-e").arg(&plain_path).arg(&address)).unwrap();
        assert!(plain_lookup.starts_with("??:"), "{plain_lookup}");
    }
    if let Some(headers) = output(Command::new("objdump").arg("-h").arg(&debug_path)) {
        let plain_headers = output(Command::new("objdump").arg("-h").arg(&plain_path)).unwrap();
        for name in [".debug_line", ".debug_info", ".debug_abbrev", ".debug_ranges", ".debug_frame"] {
            assert!(headers.contains(name), "{headers}");
            assert!(!plain_headers.contains(name), "{plain_headers}");
        }
        let frames = output(Command::new("objdump").arg("--dwarf=frames").arg(&debug_path)).unwrap();
        assert!(frames.contains("CIE"), "{frames}");
        assert!(frames.contains("FDE"), "{frames}");
        assert!(frames.contains("Return address column: 16"), "{frames}");
        let decoded = output(Command::new("objdump").arg("--dwarf=decodedline").arg(&debug_path)).unwrap();
        assert!(decoded.lines().any(|line| {
            let mut fields = line.split_whitespace();
            fields.next().is_some_and(|file| file.ends_with("callee.fl")) && fields.next() == Some("2")
        }), "{decoded}");
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
fn windows_loads_pe_and_exits_with_generated_win64_result() {
    let dir = ScratchDir::new();
    for (name, image) in ["later-entry.exe", "plain.exe", "debug.exe"]
        .into_iter().zip([generated_image()].into_iter().chain(debug_images()))
    {
        let path = dir.0.join(name);
        fs::write(&path, image).unwrap();
        let status = Command::new(&path).status().unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(status.code(), Some(STATUS), "{name}");
    }
}

#[test]
fn audit3_pe_unwind_places_set_fpreg_before_push_nonvol() {
    let src = r#"(module pe_unwind_order
  (export main)
  (defn leaf ((a I64) (b I64) (c I64) (d I64) (e I64) (f I64)) I64
    (+ (+ a b) (+ (+ c d) (+ e f))))
  (defn main ((x I64)) I64
    (let* ((a (+ x 1)) (b (+ a 2)) (c (+ b 3)) (d (+ c 4))
           (e (+ d 5)) (f (+ e 6)))
      (+ (leaf a b c d e f) (+ a (+ b (+ c (+ d (+ e f)))))))))"#;
    let mut sm = flisp_common::SourceMap::new();
    let mut syms = flisp_common::SymbolInterner::new();
    let mut origins = flisp_common::OriginTable::new();
    let mut diags = flisp_common::DiagnosticBag::new();
    let exp = flisp_expand::load_and_expand_graph(
        "pe_unwind_order",
        None,
        src,
        &[],
        flisp_expand::ExpandConfig::default(),
        &mut sm,
        &mut syms,
        &mut origins,
        &mut diags,
    );
    assert!(!diags.has_errors());
    let mut typed = flisp_types::TypeChecker::new().check_module(&exp.module, &mut syms, &mut diags).module;
    assert!(!diags.has_errors());
    flisp_opt::monomorphize_module(&mut typed, &mut syms, &mut diags);
    let ssa = flisp_opt::lower_to_ssa(&typed, &syms);
    let mut cg = flisp_codegen::X86_64Codegen::new(flisp_codegen::CallingConv::Win64);
    let compiled = cg.compile_module(&ssa);
    let mut saw_fp_with_saved = false;
    for u in &compiled.unwind_info {
        if u.has_frame_pointer && !u.saved_regs.is_empty() {
            saw_fp_with_saved = true;
            assert!(
                u.fp_set_offset > u.saved_regs.last().unwrap().0,
                "Win64 UWOP_SET_FPREG ({}) must occur after all saved_regs pushes ({:?})",
                u.fp_set_offset,
                u.saved_regs
            );
            assert!(u.fp_offset <= 15, "FrameOffset {} exceeds 4-bit Win64 limit", u.fp_offset);
        }
    }
    assert!(saw_fp_with_saved, "expected at least one Win64 function with frame pointer and callee-saved regs");
}
