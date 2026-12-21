use crate::aarch64_rt::{Aarch64LinuxRuntime, aarch64_linked_global_address, start_aarch64_linux_text};
use crate::debug_locations::with_linked_package_debug;
use crate::dwarf::{self, AddressSize};
use crate::elf::{BASE_VADDR, LINK_START_BYTES, PAGE_SIZE, build_elf64_executable_full, build_elf64_executable_with_bss, package_bss_address};
use crate::linux_rt::{LINUX_TEXT_VADDR, LinuxRuntime, append_object_constant, linked_global_address, linux_rodata_address, start_linux_text};
use crate::pe::{
    CODE_OFFSET as PE_CODE_OFFSET, ENTRY_STUB_LEN as PE_ENTRY_STUB_LEN, IMAGE_BASE,
    PeManagedLayout, TEXT_RVA, build_pe64_executable_with_bss_and_debug, build_pe64_managed_image,
    compute_pdata_size, compute_pdata_size_with_rt, package_bss_offset_with_pdata,
};
use crate::x86_64::PeUnwindInfo;
use crate::windows_rt::{WIN_BSS_SIZE, WindowsRuntime, start_windows_text, windows_linked_global_offset};
use flisp_common::{Fingerprint, Sha256, TargetTriple};
use flisp_ir::{DataReference, ExportedSymbol, GlobalSymbol, NativeConstant, NativeReference, Package, RelocKind, StackMapEntry, TypeDescriptor, exact_fn_shape_id_from_fingerprint, exact_native_type_tag, exact_tag_id_from_fingerprint};
use std::collections::HashMap;

/// Synthetic runtime globals spliced into standalone/object units by the concurrency,
/// reflection, and selective-CPS passes. Multiple linked `.flpkg` objects referencing
/// these share a single deduplicated slot per runtime global across the linked image.
pub fn is_shared_runtime_global(name: &str) -> bool {
    matches!(
        name,
        "__FLISP_CONC_RT_INIT"
            | "__FLISP_CPS_RT_INIT"
            | "__FLISP_REFL_RT_INIT"
            | "__SCHED_READY"
            | "__SCHED_CURRENT"
            | "__SCHED_TRAMP"
            | "__SCHED_YIELDING"
            | "__SCHED_RESUMING"
            | "__SCHED_PROGRESS"
            | "__OS_THREADS"
            | "__OS_LIVE_PTR"
            | "__PENDING_EXIT_SCOPES"
            | "__USER_DELIM_DEPTH"
            | "__CANCEL_SENTINEL"
            | "__RECHECK_SENTINEL"
            | "__SEND_ERR_SENTINEL"
            | "__NOOP_DECODE"
            | "__LOCAL_CHANS"
            | "__NEXT_LOCAL_CHAN_ID"
            | "__NEXT_TASK_ID"
            | "__WORKER_SCOPE"
            | "__EVAL_SEQ"
            | "__NEXT_DYN_BID"
            | "__WASM_HOST_FNS"
            | "__WASM_ACTIVE_CELLS"
            | "__cps_root_ext"
            | "__cps_root_delim"
            | "__cps_cur_ext"
            | "__cps_next_id"
            | "__cps_cur_delim"
            | "__cps_cur_task_id"
            | "__cps_scratch_depth"
            | "__cps_susp_k"
    )
}

#[derive(Clone, Debug)]
pub struct LinkConfig {
    pub target: TargetTriple,
    pub entry_symbol: String,
}

#[derive(Clone, Debug)]
pub struct LinkedImage {
    pub target: TargetTriple,
    pub image_fingerprint: Fingerprint,
    pub bytes: Vec<u8>,
    pub descriptor_count: usize,
    pub stack_map_count: usize,
    pub resolved_relocs: usize,
}

#[derive(Clone, Copy)]
enum Address {
    Code(usize),
    Data(usize),
}

#[derive(Clone, Copy)]
enum Symbol<'a> {
    Code(usize, &'a ExportedSymbol),
    Data(usize, &'a GlobalSymbol),
}

impl Symbol<'_> {
    fn address(self) -> Address {
        match self {
            Self::Code(offset, _) => Address::Code(offset),
            Self::Data(offset, _) => Address::Data(offset),
        }
    }

    fn signature(self) -> Fingerprint {
        match self {
            Self::Code(_, export) => export.linkage_signature(),
            Self::Data(_, export) => GlobalSymbol::linkage_signature(&export.type_sig, export.type_contract),
        }
    }
}

struct Module<'a> {
    pkg: &'a Package,
    code_base: usize,
    global_offsets: Vec<usize>,
    exports: HashMap<&'a str, Symbol<'a>>,
}

/// Links private machine objects by declared module and symbol.
/// Keeps type layout and root metadata in sync with the final code layout.
pub struct PrivateLinker;

impl PrivateLinker {
    pub fn link(packages: &[Package], config: &LinkConfig) -> Result<LinkedImage, String> {
        if packages.is_empty() {
            return Err("linker requires at least one package".into());
        }
        // Argument order is not part of private linkage.
        let mut ordered: Vec<_> = packages.iter().collect();
        ordered.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        let mut module_ids = HashMap::with_capacity(packages.len());
        for (id, pkg) in ordered.iter().enumerate() {
            pkg.verify_target(config.target)?;
            if module_ids.insert(pkg.name.as_str(), id).is_some() {
                return Err(format!("duplicate package `{}`", pkg.name));
            }
        }
        let entry = &config.entry_symbol;
        let (mut entry_module, function) = find_entry(entry, &module_ids, &ordered)?;
        if !function.process_entry {
            return Err(format!("entry `{entry}` must take no arguments and return Unit or an integer"));
        }

        // Exclude unrelated object bodies before decoding or interning layouts.
        // Wasm computes the exact startup graph after following live relocations.
        let mut remap = vec![usize::MAX; ordered.len()];
        let mut live = 0;
        let mut startup = if config.target == TargetTriple::Wasm32 {
            live = mark_candidate_packages(entry_module, &ordered, &module_ids, &mut remap);
            Vec::new()
        } else {
            initializer_order(entry_module, &ordered, &module_ids, |_, _| true, |id| {
                remap[id] = 0;
                live += 1;
            })?
        };
        if live != ordered.len() {
            let mut ids = remap.iter_mut();
            let mut next = 0;
            ordered.retain(|_| {
                let id = ids.next().unwrap();
                if *id == usize::MAX { return false; }
                *id = next;
                next += 1;
                true
            });
            module_ids.retain(|_, id| {
                *id = remap[*id];
                *id != usize::MAX
            });
            entry_module = remap[entry_module];
            for id in &mut startup {
                *id = remap[*id];
            }
        }
        if config.target == TargetTriple::Wasm32 {
            return crate::wasm::link_objects(&ordered, &module_ids, (entry_module, function));
        }
        let managed = ordered.iter().copied().find(|pkg| {
            let native = &pkg.data.native;
            !native.constants.is_empty()
                || !native.types.is_empty()
                || !native.relocations.is_empty()
                || (!config.target.is_linux()
                    && (!pkg.descriptors.is_empty() || !pkg.stack_maps.is_empty()))
        });
        if let Some(pkg) = managed
            && !matches!(
                config.target,
                TargetTriple::LinuxX86_64 | TargetTriple::WindowsX86_64 | TargetTriple::LinuxAarch64
            )
        {
            return Err(format!("managed native relocations are not supported for {} (`{}`)", config.target, pkg.name));
        }
        let elf = config.target.is_linux();
        enum LinkedRuntime {
            Linux(LinuxRuntime),
            Aarch64(Aarch64LinuxRuntime),
            Windows(WindowsRuntime),
        }
        let (mut code, mut runtime) = match (managed.is_some(), config.target) {
            (true, TargetTriple::LinuxX86_64) => {
                let (code, rt) = start_linux_text();
                (code, Some(LinkedRuntime::Linux(rt)))
            }
            (true, TargetTriple::LinuxAarch64) => {
                let (code, rt) = start_aarch64_linux_text();
                (code, Some(LinkedRuntime::Aarch64(rt)))
            }
            (true, TargetTriple::WindowsX86_64) => {
                let (code, rt) = start_windows_text();
                (code, Some(LinkedRuntime::Windows(rt)))
            }
            _ => (Vec::new(), None),
        };
        let startup_bytes = if elf && runtime.is_none() { LINK_START_BYTES } else { 0 };
        let mut modules = Vec::with_capacity(ordered.len());
        let mut descriptors = Vec::<TypeDescriptor>::new();
        let mut desc_ids = HashMap::new();
        let mut stack_maps = Vec::<StackMapEntry>::new();
        let mut data_bytes = 0usize;
        let mut shared_rt_globals = HashMap::<&str, usize>::new();

        for &pkg in &ordered {
            pad_code_nops(&mut code, pkg.target);
            let code_base = code.len();
            code.extend_from_slice(&pkg.native_code);
            let mut exports = HashMap::with_capacity(pkg.exports.len());
            for export in &pkg.exports {
                let offset = validate_code_offset(pkg, export.code_offset, &export.name)?;
                if exports.insert(export.name.as_str(), Symbol::Code(code_base + offset, export)).is_some() {
                    return Err(format!("duplicate export `{}::{}`", pkg.name, export.name));
                }
            }
            let mut global_offsets = Vec::with_capacity(pkg.data.globals.len());
            for global in &pkg.data.globals {
                let offset = if !global.exported && is_shared_runtime_global(&global.name) {
                    if let Some(&existing) = shared_rt_globals.get(global.name.as_str()) {
                        existing
                    } else {
                        let slot = data_bytes;
                        data_bytes = data_bytes.checked_add(8).ok_or("linked data section too large")?;
                        shared_rt_globals.insert(global.name.as_str(), slot);
                        slot
                    }
                } else {
                    let slot = data_bytes;
                    data_bytes = data_bytes.checked_add(8).ok_or("linked data section too large")?;
                    if global.exported && exports.insert(global.name.as_str(), Symbol::Data(slot, global)).is_some() {
                        return Err(format!("duplicate export `{}::{}`", pkg.name, global.name));
                    }
                    slot
                };
                global_offsets.push(offset);
            }
            if let Some(offset) = pkg.data.initializer {
                validate_code_offset(pkg, offset, "initializer")?;
            }
            modules.push(Module { pkg, code_base, global_offsets, exports });

            for d in &pkg.descriptors {
                if let Some(previous) = desc_ids.insert(d.id, d.fingerprint) {
                    if previous != d.fingerprint {
                        return Err(format!("conflicting layout for descriptor {:?} in package `{}`", d.id, pkg.name));
                    }
                } else {
                    descriptors.push(d.clone());
                }
            }
            for sm in &pkg.stack_maps {
                if sm.pc_offset as usize >= pkg.native_code.len() {
                    return Err(format!("stack map outside code for package `{}`", pkg.name));
                }
                let pc_offset = u32::try_from(code_base + sm.pc_offset as usize)
                    .ok().and_then(|offset| offset.checked_add(startup_bytes))
                    .ok_or("linked stack map offset exceeds image format")?;
                stack_maps.push(StackMapEntry {
                    pc_offset, live_ref_slots: sm.live_ref_slots.clone(), live_ref_regs: sm.live_ref_regs.clone(),
                });
            }
        }

        let entry_offset = modules[entry_module].code_base + function.code_offset as usize;

        // The platform entry stub calls a private dispatcher, which runs each
        // reachable initializer once and then tail-transfers to the user entry.
        let initializers: Vec<_> = startup.into_iter().map(|id| {
            modules[id].code_base + ordered[id].data.initializer.unwrap() as usize
        }).collect();
        let has_init_dispatcher = !initializers.is_empty();
        let entry_offset = append_initializers(&mut code, config.target, &initializers, entry_offset)?;
        let init_dispatcher_end = code.len();
        let rodata_address = match &runtime {
            Some(LinkedRuntime::Linux(rt)) => {
                let address = linux_rodata_address(code.len());
                rt.patch_startup(&mut code, None, entry_offset, address)?;
                address
            }
            Some(LinkedRuntime::Aarch64(rt)) => {
                let address = linux_rodata_address(code.len());
                rt.patch_startup(&mut code, None, entry_offset, address)?;
                address
            }
            Some(LinkedRuntime::Windows(rt)) => {
                rt.patch_startup(&mut code, None, entry_offset)?;
                0
            }
            None => {
                let entry_from_start = entry_offset as i64 + i64::from(startup_bytes);
                match config.target {
                    TargetTriple::LinuxX86_64 if i32::try_from(entry_from_start - 5).is_err() => {
                        return Err("entry is out of x86-64 call range".into());
                    }
                    TargetTriple::LinuxAarch64 => {
                        branch26(entry_from_start)?;
                    }
                    _ => {}
                }
                0
            }
        };
        let mut rodata = Vec::new();
        let mut win_dir64_offsets = Vec::new();
        let mut win_const_patches: Vec<(usize, usize)> = Vec::new();
        let mut win_global_patches: Vec<(usize, usize)> = Vec::new();

        let rt_end = if matches!(runtime, Some(LinkedRuntime::Windows(_))) {
            modules.first().map_or(code.len().min(0x40), |m| m.code_base)
        } else {
            0
        };
        let mut linked_win_unwind: Vec<PeUnwindInfo> = if config.target == TargetTriple::WindowsX86_64 {
            modules
                .iter()
                .flat_map(|m| {
                    m.pkg.data.native.unwind_functions.iter().map(move |u| PeUnwindInfo {
                        start_offset: (m.code_base + u.start_offset as usize).saturating_sub(rt_end),
                        end_offset: (m.code_base + u.end_offset as usize).saturating_sub(rt_end),
                        prolog_size: u.prolog_size,
                        has_frame_pointer: u.has_frame_pointer,
                        fp_set_offset: u.fp_set_offset,
                        fp_offset: u.fp_offset,
                        pre_fp_alloc: u.pre_fp_alloc,
                        pre_fp_alloc_offset: u.pre_fp_alloc_offset,
                        frame_size: u.frame_size,
                        saved_regs: u.saved_regs.clone(),
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        if config.target == TargetTriple::WindowsX86_64 && has_init_dispatcher {
            linked_win_unwind.push(PeUnwindInfo {
                start_offset: entry_offset.saturating_sub(rt_end),
                end_offset: init_dispatcher_end.saturating_sub(rt_end),
                prolog_size: 4, // sub rsp, 40
                has_frame_pointer: false,
                fp_set_offset: 0,
                fp_offset: 0,
                pre_fp_alloc: 0,
                pre_fp_alloc_offset: 0,
                frame_size: 40,
                saved_regs: Vec::new(),
            });
        }

        // For PE only relative displacements matter, so use the start of the
        // user code as address zero. AArch64 uses the actual ELF code address
        // because ADRP encodes virtual page differences and a scaled page offset.
        let scalar_layout = match &runtime {
            Some(LinkedRuntime::Linux(_)) => Some(ScalarDataLayout::linked_linux(data_bytes)?),
            Some(LinkedRuntime::Aarch64(_)) => Some(ScalarDataLayout::linked_aarch64(data_bytes)?),
            Some(LinkedRuntime::Windows(_)) => None,
            None => {
                let pdata_len = if config.target == TargetTriple::WindowsX86_64 {
                    compute_pdata_size(PE_ENTRY_STUB_LEN, PE_CODE_OFFSET, &linked_win_unwind)
                } else {
                    0
                };
                Some(ScalarDataLayout::new_with_pdata(config.target, code.len(), pdata_len))
            }
        };

        let mut resolved_relocs = 0usize;
        for module in &modules {
            let pkg = module.pkg;
            let imports = pkg.imports.iter().map(|import| {
                let qualified = || format!("`{}::{}` referenced from package `{}`", import.module, import.name, pkg.name);
                let symbol = module_ids.get(import.module.as_str())
                    .and_then(|&id| modules[id].exports.get(import.name.as_str())).copied()
                    .ok_or_else(|| format!("unresolved symbol {}", qualified()))?;
                if symbol.signature() != import.signature {
                    return Err(format!("incompatible signature for {}", qualified()));
                }
                Ok(symbol.address())
            }).collect::<Result<Vec<_>, String>>()?;
            let mut prev_end = 0;
            for reloc in &pkg.relocations {
                let Some(&Address::Code(target)) = imports.get(reloc.import as usize) else {
                    return Err(format!("invalid function import index {} in package `{}`", reloc.import, pkg.name));
                };
                let site = reloc.offset as usize;
                let end = check_site(pkg, site, 4)?;
                let first_byte = match (config.target, reloc.kind) {
                    (TargetTriple::LinuxX86_64 | TargetTriple::WindowsX86_64, RelocKind::X86Rel32) => {
                        site.checked_sub(1).filter(|&p| matches!(pkg.native_code[p], 0xe8 | 0xe9) && pkg.native_code[site..end] == [0; 4])
                            .ok_or_else(|| format!("x86-64 relocation in `{}` does not refer to CALL or JMP", pkg.name))?
                    }
                    (TargetTriple::LinuxAarch64, RelocKind::Aarch64Branch26) => site,
                    _ => return Err(format!("relocation {:?} does not match {}", reloc.kind, config.target)),
                };
                check_order(pkg, first_byte, end, &mut prev_end)?;
                let pos = module.code_base + site;
                let bytes = &mut code[pos..pos + 4];
                let delta = target as i64 - pos as i64;
                match reloc.kind {
                    RelocKind::X86Rel32 => {
                        let rel = i32::try_from(delta - 4).map_err(|_| "x86-64 relative branch out of range")?;
                        bytes.copy_from_slice(&rel.to_le_bytes());
                    }
                    RelocKind::Aarch64Branch26 => {
                        if !pos.is_multiple_of(4) {
                            return Err("unaligned AArch64 branch site".into());
                        }
                        let inst = u32::from_le_bytes(bytes.try_into().unwrap());
                        if !matches!(inst >> 26, 0b000101 | 0b100101) {
                            return Err("AArch64 branch relocation does not refer to a B or BL instruction".into());
                        }
                        bytes.copy_from_slice(&((inst & 0xFC00_0000) | branch26(delta)?).to_le_bytes());
                    }
                }
            }
            let mut branches = pkg.relocations.iter().peekable();
            let mut prev_end = 0;
            for reloc in &pkg.data.relocations {
                let offset = match reloc.target {
                    DataReference::Local(slot) if (slot as usize) < module.global_offsets.len() => module.global_offsets[slot as usize],
                    DataReference::Import(index) => match imports.get(index as usize) {
                        Some(&Address::Data(offset)) => offset,
                        _ => return Err(format!("invalid data import index {index} in package `{}`", pkg.name)),
                    },
                    DataReference::Local(slot) => return Err(format!("invalid local global slot {slot} in package `{}`", pkg.name)),
                };
                let site = reloc.offset as usize;
                let mut tls_slot_reloc = false;
                let (first_byte, end) = match config.target {
                    TargetTriple::LinuxX86_64 | TargetTriple::WindowsX86_64 => {
                        let end = check_site(pkg, site, 4)?;
                        let expected_mov = if config.target == TargetTriple::WindowsX86_64 { 0xB9 } else { 0xBF };
                        if runtime.is_some()
                            && site >= 1
                            && pkg.native_code[site - 1] == expected_mov
                            && pkg.native_code[site..end] == [0; 4]
                        {
                            tls_slot_reloc = true;
                            (site - 1, end)
                        } else {
                            let opcode = site.checked_sub(3).filter(|&start| {
                                matches!(pkg.native_code[start..site], [0x48, 0x8b | 0x89, 0x05]) && pkg.native_code[site..end] == [0; 4]
                            });
                            (opcode.ok_or_else(|| format!("invalid x86-64 data relocation instruction in `{}`", pkg.name))?, end)
                        }
                    }
                    TargetTriple::LinuxAarch64 => {
                        if runtime.is_some()
                            && site + 4 <= pkg.native_code.len()
                            && u32::from_le_bytes(pkg.native_code[site..site + 4].try_into().unwrap()) == 0xD280_0000
                        {
                            tls_slot_reloc = true;
                            (site, check_site(pkg, site, 4)?)
                        } else {
                            (site, check_site(pkg, site, 8)?)
                        }
                    }
                    TargetTriple::Wasm32 => unreachable!("validated native target"),
                };
                check_order(pkg, first_byte, end, &mut prev_end)?;
                while branches.peek().is_some_and(|r| r.offset as usize + 4 <= first_byte) {
                    branches.next();
                }
                if branches.peek().is_some_and(|r| {
                    (r.offset as usize - usize::from(r.kind == RelocKind::X86Rel32)) < end
                }) {
                    return Err(format!("overlapping code and data relocations in package `{}`", pkg.name));
                }
                if tls_slot_reloc {
                    if !offset.is_multiple_of(8) || offset / 8 >= 8192 {
                        return Err(format!("managed global slot out of bounds (offset {offset}) in package `{}`", pkg.name));
                    }
                    let slot = (offset / 8) as u32;
                    let pos = module.code_base + site;
                    match config.target {
                        TargetTriple::LinuxX86_64 | TargetTriple::WindowsX86_64 => {
                            code[pos..pos + 4].copy_from_slice(&slot.to_le_bytes());
                        }
                        TargetTriple::LinuxAarch64 => {
                            let patched = 0xD280_0000u32 | (slot << 5);
                            code[pos..pos + 4].copy_from_slice(&patched.to_le_bytes());
                        }
                        TargetTriple::Wasm32 => unreachable!("validated native target"),
                    }
                } else if let Some(layout) = &scalar_layout {
                    layout.patch(&mut code, module.code_base + site, offset)?;
                } else {
                    win_global_patches.push((module.code_base + site, offset));
                }
            }
            match &mut runtime {
                Some(LinkedRuntime::Linux(rt)) => {
                    link_native_data(module, &mut code, &mut rodata, rodata_address, rt)?;
                }
                Some(LinkedRuntime::Aarch64(rt)) => {
                    link_aarch64_native_data(module, &mut code, &mut rodata, rodata_address, rt)?;
                }
                Some(LinkedRuntime::Windows(rt)) => {
                    link_windows_native_data(
                        module, &mut code, &mut rodata, rt,
                        &mut win_dir64_offsets, &mut win_const_patches,
                    )?;
                }
                None => {}
            }
            resolved_relocs += pkg.relocations.len() + pkg.data.relocations.len() + pkg.data.native.relocations.len();
        }

        let win_layout = if let Some(LinkedRuntime::Windows(rt)) = &runtime {
            let global_base = windows_linked_global_offset(data_bytes)?;
            let pdata_size = compute_pdata_size_with_rt(rt_end, rt_end, &rt.unwind_info, &linked_win_unwind);
            let pe_layout = PeManagedLayout::compute(code.len(), rodata.len(), &win_dir64_offsets, WIN_BSS_SIZE, pdata_size)?;
            for (pos, ro_off) in win_const_patches {
                let target_rva = pe_layout.rodata_rva + ro_off;
                let disp = i32::try_from(target_rva as i64 - (pe_layout.text_rva + pos + 4) as i64)
                    .map_err(|_| "Windows native constant out of RIP-relative range")?;
                code[pos..pos + 4].copy_from_slice(&disp.to_le_bytes());
            }
            let global_layout = ScalarDataLayout {
                code_address: pe_layout.text_rva as u64,
                data_address: (pe_layout.bss_rva + global_base) as u64,
                arm: false,
            };
            for (pos, offset) in win_global_patches {
                global_layout.patch(&mut code, pos, offset)?;
            }
            rt.finalize_rip_patches(&mut code, &pe_layout)?;
            Some(pe_layout)
        } else {
            None
        };

        let mut h = Sha256::new();
        h.update_str(config.target.triple_str());
        h.update_str(&config.entry_symbol);
        for module in &modules {
            h.update(&module.pkg.interface_fingerprint.0);
            h.update(&module.pkg.repr_fingerprint.0);
        }
        h.update_u64(data_bytes as u64);
        h.update(&code);
        h.update(&rodata);
        let image_fingerprint = h.finalize();
        let has_debug = modules.iter().any(|m| !m.pkg.data.debug.is_empty());
        let bytes = match (&runtime, win_layout) {
            (Some(LinkedRuntime::Linux(_) | LinkedRuntime::Aarch64(_)), _) => {
                if has_debug {
                    let entries: Vec<_> = modules.iter()
                        .filter(|m| !m.pkg.data.debug.is_empty())
                        .map(|m| (&m.pkg.data.debug, m.code_base))
                        .collect();
                    with_linked_package_debug(&entries, |seqs| {
                        build_elf64_executable_full(config.target, &code, &rodata, &descriptors, &stack_maps, &image_fingerprint.0, seqs)
                    })
                } else {
                    build_elf64_executable_full(config.target, &code, &rodata, &descriptors, &stack_maps, &image_fingerprint.0, &[])
                }
            }
            (Some(LinkedRuntime::Windows(rt)), Some(pe_layout)) => {
                if has_debug {
                    let entries: Vec<_> = modules.iter()
                        .filter(|m| !m.pkg.data.debug.is_empty())
                        .map(|m| (&m.pkg.data.debug, m.code_base))
                        .collect();
                    let debug_sections = with_linked_package_debug(&entries, |seqs| {
                        dwarf::encode(seqs, IMAGE_BASE + TEXT_RVA as u64, code.len(), 1, AddressSize::Bits64)
                    });
                    build_pe64_managed_image(&code, &rodata, &pe_layout, rt_end, &rt.unwind_info, &linked_win_unwind, debug_sections.as_ref())?
                } else {
                    build_pe64_managed_image(&code, &rodata, &pe_layout, rt_end, &rt.unwind_info, &linked_win_unwind, None)?
                }
            }
            _ if elf => {
                if has_debug {
                    let entries: Vec<_> = modules.iter()
                        .filter(|m| !m.pkg.data.debug.is_empty())
                        .map(|m| (&m.pkg.data.debug, startup_bytes as usize + m.code_base))
                        .collect();
                    with_linked_package_debug(&entries, |seqs| {
                        build_elf64_executable_with_bss(config.target, &code, entry_offset, &descriptors, &stack_maps, &image_fingerprint.0, data_bytes, seqs)
                    })
                } else {
                    build_elf64_executable_with_bss(config.target, &code, entry_offset, &descriptors, &stack_maps, &image_fingerprint.0, data_bytes, &[])
                }
            }
            _ => {
                if has_debug {
                    let entries: Vec<_> = modules.iter()
                        .filter(|m| !m.pkg.data.debug.is_empty())
                        .map(|m| (&m.pkg.data.debug, PE_CODE_OFFSET + m.code_base))
                        .collect();
                    let debug_sections = with_linked_package_debug(&entries, |seqs| {
                        dwarf::encode(seqs, IMAGE_BASE + TEXT_RVA as u64, PE_CODE_OFFSET + code.len(), 1, AddressSize::Bits64)
                    });
                    build_pe64_executable_with_bss_and_debug(&code, entry_offset, data_bytes, debug_sections.as_ref(), &linked_win_unwind)?
                } else {
                    build_pe64_executable_with_bss_and_debug(&code, entry_offset, data_bytes, None, &linked_win_unwind)?
                }
            }
        };
        Ok(LinkedImage {
            target: config.target, image_fingerprint, bytes, descriptor_count: descriptors.len(),
            stack_map_count: stack_maps.len(), resolved_relocs,
        })
    }
}

fn link_native_data(
    module: &Module<'_>, code: &mut [u8], rodata: &mut Vec<u8>, rodata_address: u64, runtime: &LinuxRuntime,
) -> Result<(), String> {
    let pkg = module.pkg;
    let code_address = LINUX_TEXT_VADDR + module.code_base as u64;
    let mut constants = Vec::with_capacity(pkg.data.native.constants.len());
    for constant in &pkg.data.native.constants {
        if let NativeConstant::ClosedFunction { entry } = constant {
            validate_code_offset(pkg, *entry, "closed function constant")?;
            if !entry.is_multiple_of(16) {
                return Err(format!("unaligned closed function entry in package `{}`", pkg.name));
            }
        }
        constants.push(append_object_constant(rodata, constant, code_address));
    }
    let text = &mut code[module.code_base..module.code_base + pkg.native_code.len()];
    let mut previous_end = 0;
    for reloc in &pkg.data.native.relocations {
        let site = reloc.offset as usize;
        let (prefix, suffix) = match reloc.target {
            NativeReference::Constant(_) => (3, 4),
            NativeReference::RuntimeHelper(crate::x86_64::cpu::CPU_SLOT) => (2, 4),
            NativeReference::RuntimeHelper(_) => (1, 4),
            NativeReference::TypeTag(_) => (2, 8),
        };
        let start = site.checked_sub(prefix).ok_or_else(|| format!("native relocation outside code for package `{}`", pkg.name))?;
        let end = check_site(pkg, site, suffix)?;
        check_order(pkg, start, end, &mut previous_end)?;
        // Each of the two other relocation lists has already been checked
        // for ordered, non-overlapping instruction ranges.
        let branches = &pkg.relocations;
        let globals = &pkg.data.relocations;
        let global_inst_start = |r_off: usize| -> usize {
            if r_off >= 3 && matches!(pkg.native_code[r_off - 3..r_off], [0x48, 0x8b | 0x89, 0x05]) {
                r_off - 3
            } else {
                r_off.saturating_sub(1)
            }
        };
        if branches.get(branches.partition_point(|r| r.offset as usize + 4 <= start))
                .is_some_and(|r| (r.offset as usize - 1) < end)
            || globals.get(globals.partition_point(|r| r.offset as usize + 4 <= start))
                .is_some_and(|r| global_inst_start(r.offset as usize) < end)
        {
            return Err(format!("overlapping native relocations in package `{}`", pkg.name));
        }
        match reloc.target {
            NativeReference::Constant(index) => {
                let &offset = constants.get(index as usize)
                    .ok_or_else(|| format!("invalid native constant index {index} in package `{}`", pkg.name))?;
                if !matches!(pkg.native_code[start..site], [0x48 | 0x4c, 0x8d, modrm] if modrm & 0xc7 == 5)
                    || pkg.native_code[site..end] != [0; 4]
                {
                    return Err(format!("invalid x86-64 constant relocation instruction in `{}`", pkg.name));
                }
                // AMD64 psABI PC32 uses S + A - P; the displacement's addend
                // is -4 because RIP is measured after the four-byte field.
                let delta = i128::from(rodata_address + offset as u64) - i128::from(code_address) - site as i128 - 4;
                let disp = i32::try_from(delta).map_err(|_| format!("native constant out of RIP-relative range in package `{}`", pkg.name))?;
                text[site..end].copy_from_slice(&disp.to_le_bytes());
            }
            NativeReference::RuntimeHelper(id) => runtime.patch_helper(text, code_address as usize, site, id)
                .map_err(|err| format!("{err} in package `{}`", pkg.name))?,
            NativeReference::TypeTag(index) => {
                let ty = pkg.data.native.types.get(index as usize)
                    .ok_or_else(|| format!("invalid native type index {index} in package `{}`", pkg.name))?;
                if !matches!(pkg.native_code[start..site], [0x48 | 0x49, 0xb8..=0xbf])
                    || pkg.native_code[site..end] != [0; 8]
                {
                    return Err(format!("invalid x86-64 type relocation instruction in `{}`", pkg.name));
                }
                let id = if ty.callable_effects.is_some() {
                    exact_fn_shape_id_from_fingerprint(ty.shape)
                } else {
                    exact_tag_id_from_fingerprint(ty.shape)
                };
                let tag = exact_native_type_tag(id, ty.reference, ty.family, ty.callable_effects)
                    .ok_or("linked native type table exhausted")?;
                text[site..end].copy_from_slice(&tag.to_le_bytes());
            }
        }
    }
    Ok(())
}

fn link_windows_native_data(
    module: &Module<'_>,
    code: &mut [u8],
    rodata: &mut Vec<u8>,
    runtime: &mut WindowsRuntime,
    dir64_offsets: &mut Vec<usize>,
    const_patches: &mut Vec<(usize, usize)>,
) -> Result<(), String> {
    let pkg = module.pkg;
    let code_address = IMAGE_BASE + TEXT_RVA as u64 + module.code_base as u64;
    let mut constants = Vec::with_capacity(pkg.data.native.constants.len());
    for constant in &pkg.data.native.constants {
        if let NativeConstant::ClosedFunction { entry } = constant {
            validate_code_offset(pkg, *entry, "closed function constant")?;
            if !entry.is_multiple_of(16) {
                return Err(format!("unaligned closed function entry in package `{}`", pkg.name));
            }
        }
        let off = append_object_constant(rodata, constant, code_address);
        if matches!(constant, NativeConstant::ClosedFunction { .. }) {
            // Word +16 holds the absolute code pointer that needs IMAGE_REL_BASED_DIR64 under ASLR.
            dir64_offsets.push(off + 16);
        }
        constants.push(off);
    }
    let text = &mut code[module.code_base..module.code_base + pkg.native_code.len()];
    let mut previous_end = 0;
    for reloc in &pkg.data.native.relocations {
        let site = reloc.offset as usize;
        let (prefix, suffix) = match reloc.target {
            NativeReference::Constant(_) => (3, 4),
            NativeReference::RuntimeHelper(crate::x86_64::cpu::CPU_SLOT) => (2, 4),
            NativeReference::RuntimeHelper(_) => (1, 4),
            NativeReference::TypeTag(_) => (2, 8),
        };
        let start = site.checked_sub(prefix)
            .ok_or_else(|| format!("native relocation outside code for package `{}`", pkg.name))?;
        let end = check_site(pkg, site, suffix)?;
        check_order(pkg, start, end, &mut previous_end)?;
        let branches = &pkg.relocations;
        let globals = &pkg.data.relocations;
        let global_inst_start = |r_off: usize| -> usize {
            if r_off >= 3 && matches!(pkg.native_code[r_off - 3..r_off], [0x48, 0x8b | 0x89, 0x05]) {
                r_off - 3
            } else {
                r_off.saturating_sub(1)
            }
        };
        if branches.get(branches.partition_point(|r| r.offset as usize + 4 <= start))
                .is_some_and(|r| (r.offset as usize - 1) < end)
            || globals.get(globals.partition_point(|r| r.offset as usize + 4 <= start))
                .is_some_and(|r| global_inst_start(r.offset as usize) < end)
        {
            return Err(format!("overlapping native relocations in package `{}`", pkg.name));
        }
        match reloc.target {
            NativeReference::Constant(index) => {
                let &offset = constants.get(index as usize)
                    .ok_or_else(|| format!("invalid native constant index {index} in package `{}`", pkg.name))?;
                if !matches!(pkg.native_code[start..site], [0x48 | 0x4c, 0x8d, modrm] if modrm & 0xc7 == 5)
                    || pkg.native_code[site..end] != [0; 4]
                {
                    return Err(format!("invalid x86-64 constant relocation instruction in `{}`", pkg.name));
                }
                const_patches.push((module.code_base + site, offset));
            }
            NativeReference::RuntimeHelper(id) => runtime
                .patch_helper(text, module.code_base, site, id)
                .map_err(|err| format!("{err} in package `{}`", pkg.name))?,
            NativeReference::TypeTag(index) => {
                let ty = pkg.data.native.types.get(index as usize)
                    .ok_or_else(|| format!("invalid native type index {index} in package `{}`", pkg.name))?;
                if !matches!(pkg.native_code[start..site], [0x48 | 0x49, 0xb8..=0xbf])
                    || pkg.native_code[site..end] != [0; 8]
                {
                    return Err(format!("invalid x86-64 type relocation instruction in `{}`", pkg.name));
                }
                let id = if ty.callable_effects.is_some() {
                    exact_fn_shape_id_from_fingerprint(ty.shape)
                } else {
                    exact_tag_id_from_fingerprint(ty.shape)
                };
                let tag = exact_native_type_tag(id, ty.reference, ty.family, ty.callable_effects)
                    .ok_or("linked native type table exhausted")?;
                text[site..end].copy_from_slice(&tag.to_le_bytes());
            }
        }
    }
    Ok(())
}

fn link_aarch64_native_data(
    module: &Module<'_>,
    code: &mut [u8],
    rodata: &mut Vec<u8>,
    rodata_address: u64,
    runtime: &Aarch64LinuxRuntime,
) -> Result<(), String> {
    let pkg = module.pkg;
    let code_address = LINUX_TEXT_VADDR + module.code_base as u64;
    let mut constants = Vec::with_capacity(pkg.data.native.constants.len());
    for constant in &pkg.data.native.constants {
        if let NativeConstant::ClosedFunction { entry } = constant {
            validate_code_offset(pkg, *entry, "closed function constant")?;
        }
        constants.push(append_object_constant(rodata, constant, code_address));
    }
    let text = &mut code[module.code_base..module.code_base + pkg.native_code.len()];
    let mut previous_end = 0;
    for reloc in &pkg.data.native.relocations {
        let site = reloc.offset as usize;
        if !site.is_multiple_of(4) {
            return Err(format!("unaligned AArch64 native relocation in `{}`", pkg.name));
        }
        let width = match reloc.target {
            NativeReference::Constant(_) => 8,
            NativeReference::RuntimeHelper(_) => 4,
            NativeReference::TypeTag(_) => 16,
        };
        let end = check_site(pkg, site, width)?;
        check_order(pkg, site, end, &mut previous_end)?;
        // Enforce non-overlap with branch (4B at offset) and global (4B movz TLS slot or 8B adrp+add) relocations.
        let branches = &pkg.relocations;
        let globals = &pkg.data.relocations;
        let global_width = |r: &flisp_ir::DataRelocation| -> usize {
            let off = r.offset as usize;
            if off + 4 <= pkg.native_code.len()
                && u32::from_le_bytes(pkg.native_code[off..off + 4].try_into().unwrap()) == 0xD280_0000
            {
                4
            } else {
                8
            }
        };
        if branches.get(branches.partition_point(|r| r.offset as usize + 4 <= site))
                .is_some_and(|r| (r.offset as usize) < end)
            || globals.get(globals.partition_point(|r| r.offset as usize + global_width(r) <= site))
                .is_some_and(|r| (r.offset as usize) < end)
        {
            return Err(format!("overlapping AArch64 native relocations in package `{}`", pkg.name));
        }
        match reloc.target {
            NativeReference::Constant(index) => {
                let &offset = constants
                    .get(index as usize)
                    .ok_or_else(|| format!("invalid native constant index {index} in package `{}`", pkg.name))?;
                let adrp = u32::from_le_bytes(text[site..site + 4].try_into().unwrap());
                let add = u32::from_le_bytes(text[site + 4..site + 8].try_into().unwrap());
                if (adrp & 0x9F00_0000) != 0x9000_0000 || (add & 0xFFC0_0000) != 0x9100_0000 {
                    return Err(format!("invalid AArch64 constant relocation instruction in `{}`", pkg.name));
                }
                let pc = code_address + site as u64;
                let addr = rodata_address + offset as u64;
                let pages = (addr >> 12) as i64 - (pc >> 12) as i64;
                if !(-(1 << 20)..(1 << 20)).contains(&pages) {
                    return Err(format!("AArch64 native constant out of page range in `{}`", pkg.name));
                }
                let p = pages as u32;
                let adrp_patched = (adrp & 0x9F00_001F) | ((p & 3) << 29) | (((p >> 2) & 0x7FFFF) << 5);
                let add_patched = (add & 0xFFC0_03FF) | (((addr as u32) & 0xFFF) << 10);
                text[site..site + 4].copy_from_slice(&adrp_patched.to_le_bytes());
                text[site + 4..site + 8].copy_from_slice(&add_patched.to_le_bytes());
            }
            NativeReference::RuntimeHelper(id) => runtime
                .patch_helper(text, module.code_base, site, id)
                .map_err(|err| format!("{err} in package `{}`", pkg.name))?,
            NativeReference::TypeTag(index) => {
                let ty = pkg.data.native.types.get(index as usize)
                    .ok_or_else(|| format!("invalid native type index {index} in package `{}`", pkg.name))?;
                let w0 = u32::from_le_bytes(text[site..site + 4].try_into().unwrap());
                let w1 = u32::from_le_bytes(text[site + 4..site + 8].try_into().unwrap());
                let w2 = u32::from_le_bytes(text[site + 8..site + 12].try_into().unwrap());
                let w3 = u32::from_le_bytes(text[site + 12..site + 16].try_into().unwrap());
                let rd = w0 & 0x1F;
                if (w0 & 0xFFFF_FFE0) != 0xD280_0000
                    || (w1 & 0xFFFF_FFFF) != (0xF2A0_0000 | rd)
                    || (w2 & 0xFFFF_FFFF) != (0xF2C0_0000 | rd)
                    || (w3 & 0xFFFF_FFFF) != (0xF2E0_0000 | rd)
                {
                    return Err(format!("invalid AArch64 type relocation instruction in `{}`", pkg.name));
                }
                let id = if ty.callable_effects.is_some() {
                    exact_fn_shape_id_from_fingerprint(ty.shape)
                } else {
                    exact_tag_id_from_fingerprint(ty.shape)
                };
                let tag = exact_native_type_tag(id, ty.reference, ty.family, ty.callable_effects)
                    .ok_or("linked native type table exhausted")?;
                for (i, shift) in [0u32, 16, 32, 48].into_iter().enumerate() {
                    let chunk = ((tag >> shift) & 0xFFFF) as u32;
                    let op = if shift == 0 { 0xD280_0000 } else { 0xF280_0000 | ((shift / 16) << 21) };
                    let inst = op | (chunk << 5) | rd;
                    text[site + i * 4..site + (i + 1) * 4].copy_from_slice(&inst.to_le_bytes());
                }
            }
        }
    }
    Ok(())
}

fn validate_code_offset(pkg: &Package, offset: u32, name: &str) -> Result<usize, String> {
    let offset = offset as usize;
    if offset >= pkg.native_code.len() || (pkg.target == TargetTriple::LinuxAarch64 && !offset.is_multiple_of(4)) {
        return Err(format!("invalid code offset for `{}::{name}`", pkg.name));
    }
    Ok(offset)
}

fn check_site(pkg: &Package, site: usize, width: usize) -> Result<usize, String> {
    site.checked_add(width).filter(|&end| end <= pkg.native_code.len())
        .ok_or_else(|| format!("relocation outside code for package `{}`", pkg.name))
}

fn check_order(pkg: &Package, first_byte: usize, end: usize, previous_end: &mut usize) -> Result<(), String> {
    if first_byte < *previous_end {
        return Err(format!("overlapping or unordered relocations in package `{}`", pkg.name));
    }
    *previous_end = end;
    Ok(())
}

fn find_entry<'a>(
    entry: &str, module_ids: &HashMap<&str, usize>, ordered: &[&'a Package],
) -> Result<(usize, &'a ExportedSymbol), String> {
    let get = |id: usize, name: &str| {
        let pkg = ordered[id];
        if let Some(function) = pkg.exports.iter().find(|export| export.name == name) {
            Some(Some(function))
        } else if pkg.data.globals.iter().any(|global| global.exported && global.name == name) {
            Some(None)
        } else {
            None
        }
    };
    let (id, symbol) = if let Some((package, name)) = entry.rsplit_once("::") {
        module_ids.get(package).and_then(|&id| get(id, name).map(|symbol| (id, symbol)))
    } else {
        let mut matches = (0..ordered.len()).filter_map(|id| get(id, entry).map(|symbol| (id, symbol)));
        let first = matches.next();
        if matches.next().is_some() {
            return Err(format!("ambiguous entry `{entry}`; qualify it with its package name"));
        }
        first
    }.ok_or_else(|| format!("entry `{entry}` not found"))?;
    let function = symbol.ok_or_else(|| format!("entry `{entry}` must be a function"))?;
    Ok((id, function))
}

// Wasm follows the live symbol subgraph after decoding these candidates.
// Missing providers and cycles in unused bodies do not belong to that subgraph.
fn mark_candidate_packages(
    entry: usize, modules: &[&Package], module_ids: &HashMap<&str, usize>, marks: &mut [usize],
) -> usize {
    let mut queue = vec![entry];
    marks[entry] = 0;
    let mut next = 0;
    while let Some(&id) = queue.get(next) {
        next += 1;
        let pkg = modules[id];
        let names = pkg.data.runtime_dependencies.iter().map(|d| d.module.as_str())
            .chain(pkg.imports.iter().map(|i| i.module.as_str()));
        for name in names {
            if let Some(&dependency) = module_ids.get(name) && marks[dependency] == usize::MAX {
                marks[dependency] = 0;
                queue.push(dependency);
            }
        }
    }
    queue.len()
}

pub(crate) fn initializer_order(
    entry: usize, modules: &[&Package], module_ids: &HashMap<&str, usize>,
    is_live_import: impl Fn(usize, usize) -> bool, mut visit: impl FnMut(usize),
) -> Result<Vec<usize>, String> {
    enum Visit { New, Active(usize), Done }
    let mut visits: Vec<_> = (0..modules.len()).map(|_| Visit::New).collect();
    let mut stack = vec![(entry, 0)];
    let mut active_initializers = usize::from(modules[entry].data.initializer.is_some());
    visits[entry] = Visit::Active(0);
    let mut order = Vec::new();
    while let Some((id, next)) = stack.last_mut() {
        let pkg = modules[*id];
        let declared = &pkg.data.runtime_dependencies;
        let edge = if let Some(d) = declared.get(*next) {
            Some((d.module.as_str(), d.initialization_required))
        } else {
            let import = *next - declared.len();
            let edge = pkg.imports.get(import);
            if edge.is_some() && !is_live_import(*id, import) {
                *next += 1;
                continue;
            }
            edge.map(|i| (i.module.as_str(), false))
        };
        if let Some((name, requires_initializer)) = edge {
            *next += 1;
            let Some(&dependency) = module_ids.get(name) else {
                if requires_initializer {
                    return Err(format!("missing initializer package `{name}` required by `{}`", pkg.name));
                }
                continue; // The relocation pass reports the missing qualified symbol.
            };
            match visits[dependency] {
                Visit::New => {
                    visits[dependency] = Visit::Active(active_initializers);
                    active_initializers += usize::from(modules[dependency].data.initializer.is_some());
                    stack.push((dependency, 0));
                }
                Visit::Active(before) if requires_initializer || active_initializers != before => {
                    return Err(format!("initializer dependency cycle from `{}` to `{name}`", pkg.name));
                }
                _ => {}
            }
        } else {
            visits[*id] = Visit::Done;
            visit(*id);
            if pkg.data.initializer.is_some() {
                active_initializers -= 1;
                order.push(*id);
            }
            stack.pop();
        }
    }
    Ok(order)
}

pub(crate) fn append_initializers(code: &mut Vec<u8>, target: TargetTriple, initializers: &[usize], entry: usize) -> Result<usize, String> {
    if initializers.is_empty() {
        return Ok(entry);
    }
    pad_code_nops(code, target);
    let start = code.len();
    if target == TargetTriple::LinuxAarch64 {
        code.extend_from_slice(&0xA9BF_7BFDu32.to_le_bytes()); // stp x29, x30, [sp, #-16]!
        for &init in initializers {
            let bl = 0x9400_0000 | branch26(init as i64 - code.len() as i64)?;
            code.extend_from_slice(&bl.to_le_bytes());
        }
        code.extend_from_slice(&0xA8C1_7BFDu32.to_le_bytes()); // ldp x29, x30, [sp], #16
        let b = 0x1400_0000 | branch26(entry as i64 - code.len() as i64)?;
        code.extend_from_slice(&b.to_le_bytes());
    } else {
        let frame = if target == TargetTriple::WindowsX86_64 { 40 } else { 8 };
        code.extend_from_slice(&[0x48, 0x83, 0xec, frame]);
        let branch = |code: &mut Vec<u8>, opcode, target: usize| -> Result<(), String> {
            let rel = i32::try_from(target as i64 - code.len() as i64 - 5).map_err(|_| "initializer dispatcher out of branch range")?;
            code.push(opcode);
            code.extend_from_slice(&rel.to_le_bytes());
            Ok(())
        };
        for &init in initializers {
            branch(code, 0xe8, init)?;
        }
        code.extend_from_slice(&[0x48, 0x83, 0xc4, frame]);
        branch(code, 0xe9, entry)?;
    }
    Ok(start)
}

fn pad_code_nops(code: &mut Vec<u8>, target: TargetTriple) {
    let aligned = code.len().next_multiple_of(16);
    if target == TargetTriple::LinuxAarch64 {
        while code.len() + 4 <= aligned {
            code.extend_from_slice(&0xD503_201Fu32.to_le_bytes()); // AArch64 NOP
        }
        code.resize(aligned, 0);
    } else {
        code.resize(aligned, 0x90); // x86-64 NOP
    }
}

pub(crate) struct ScalarDataLayout {
    code_address: u64,
    data_address: u64,
    arm: bool,
}

impl ScalarDataLayout {
    pub(crate) fn new_with_pdata(target: TargetTriple, code_len: usize, pdata_len: usize) -> Self {
        let (code_address, data_address) = if target.is_linux() {
            (BASE_VADDR + PAGE_SIZE + u64::from(LINK_START_BYTES), package_bss_address(code_len))
        } else {
            (0, package_bss_offset_with_pdata(code_len, pdata_len) as u64)
        };
        Self { code_address, data_address, arm: target == TargetTriple::LinuxAarch64 }
    }

    fn linked_linux(data_bytes: usize) -> Result<Self, String> {
        Ok(Self { code_address: LINUX_TEXT_VADDR, data_address: linked_global_address(data_bytes)?, arm: false })
    }

    fn linked_aarch64(data_bytes: usize) -> Result<Self, String> {
        Ok(Self { code_address: LINUX_TEXT_VADDR, data_address: aarch64_linked_global_address(data_bytes)?, arm: true })
    }

    pub(crate) fn patch(&self, code: &mut [u8], pos: usize, data_offset: usize) -> Result<(), String> {
        let address = self.data_address + data_offset as u64;
        let pc = self.code_address + pos as u64;
        if self.arm {
            patch_arm_data(&mut code[pos..pos + 8], pc, address)
        } else {
            let disp = i32::try_from(address as i64 - pc as i64 - 4).map_err(|_| "x86-64 data relocation out of range")?;
            code[pos..pos + 4].copy_from_slice(&disp.to_le_bytes());
            Ok(())
        }
    }
}

fn patch_arm_data(bytes: &mut [u8], pc: u64, address: u64) -> Result<(), String> {
    let adrp = u32::from_le_bytes(bytes[..4].try_into().unwrap());
    let access = u32::from_le_bytes(bytes[4..].try_into().unwrap());
    if !pc.is_multiple_of(4) || !address.is_multiple_of(8) || adrp != 0x9000_0008
        || !matches!(access & 0xffff_ffe0, 0xf940_0100 | 0xf900_0100)
    {
        return Err("AArch64 data relocation requires ADRP x8, then an aligned scalar LDR or STR".into());
    }
    // Equivalent to ADR_PREL_PG_HI21 followed by LDST64_ABS_LO12_NC.
    let pages = (address >> 12) as i64 - (pc >> 12) as i64;
    if !(-(1 << 20)..(1 << 20)).contains(&pages) {
        return Err("AArch64 data relocation out of page range".into());
    }
    let pages = pages as u32;
    bytes[..4].copy_from_slice(&(adrp | ((pages & 3) << 29) | (((pages >> 2) & 0x7ffff) << 5)).to_le_bytes());
    bytes[4..].copy_from_slice(&(access | (((address as u32 & 0xfff) >> 3) << 10)).to_le_bytes());
    Ok(())
}

pub(crate) fn branch26(delta: i64) -> Result<u32, String> {
    if delta % 4 != 0 || !(-(1 << 27)..(1 << 27)).contains(&delta) {
        return Err("AArch64 relative call out of range or unaligned".into());
    }
    Ok(((delta / 4) as u32) & 0x03FF_FFFF)
}
