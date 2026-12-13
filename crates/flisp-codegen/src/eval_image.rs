//! Relocatable `FLJX` machine-code image emitted by the full optimizing Rust compiler
//! (`X86_64Codegen` / `Aarch64Codegen`) for in-process standalone native `eval`.
//!
//! Binary layout (all little-endian):
//! - `[0..4]`   magic `0x584A_4C46` (`"FLJX"`)
//! - `[4..8]`   `entry_off: u32` (byte offset of `__eval_entry` inside `code`)
//! - `[8..12]`  `code_len: u32` (16-byte aligned; includes local PC-relative const/global helpers)
//! - `[12..16]` `rodata_len: u32` (16-byte aligned; placed at `base + 32 + code_len + stub_count * 16`)
//! - `[16..20]` `stub_count: u32` (number of 16-byte jump stubs patched from `BSS_RT_TABLE`)
//! - `[20..24]` `global_count: u32` (number of 8-byte GC-traced global slots owned by this image)
//! - `[24 .. 24 + code_len]` code bytes
//! - `[24 + code_len .. + rodata_len]` position-independent rodata constant pool
//! - `[24 + code_len + rodata_len .. + stub_count * 4]` `u32` `RuntimeHelper` IDs (1..=35)

use crate::aarch64::Aarch64Codegen;
use crate::linux_rt::{
    add_rr, append_string_object, lea_rm, mov_mr, mov_rm, mov_rr,
};
use crate::runtime_abi::{ConstPoolBase, ModuleConstPool, RuntimeHelper};
use crate::x86_64::{CallingConv, R10, R11, R12, R13, RAX, RCX, RDI, RDX, RSI, X86_64Codegen};
use flisp_common::{SymbolInterner, TargetTriple};
use flisp_ir::{BindingId, InstOp, NativeTypeTags, SsaModule, TypeDef};
use std::collections::HashMap;

pub const FLJX_MAGIC: u32 = 0x584A_4C46; // "FLJX"
/// Extra runtime table slot (`BSS_RT_TABLE[35]`) for GC-heap cloning of FLJX rodata BigInts.
pub const FLJX_HELPER_CLONE_BIGINT: u32 = 35;

fn compact_fljx_globals(module: &SsaModule) -> Result<(SsaModule, u32), String> {
    let mut compacted = module.clone();
    let mut map: HashMap<BindingId, BindingId> = HashMap::new();
    let mut next_id: u32 = 0;
    for f in &mut compacted.functions {
        for block in &mut f.blocks {
            for inst in &mut block.insts {
                match &mut inst.op {
                    InstOp::LoadGlobal(id) | InstOp::StoreGlobal(id, _) => {
                        let mapped = *map.entry(*id).or_insert_with(|| {
                            let assigned = BindingId(next_id);
                            next_id += 1;
                            assigned
                        });
                        *id = mapped;
                    }
                    _ => {}
                }
            }
        }
    }
    if next_id > 1_048_576 {
        return Err(format!("eval unit uses {next_id} globals, exceeding FLJX limit"));
    }
    Ok((compacted, next_id))
}

/// Compile an `SsaModule` (whose entry is `entry_name`, typically `"__eval_entry"`) into a
/// relocatable `FLJX` image executable by any standalone binary for `target`.
pub fn build_fljx_eval_image(
    module: &SsaModule,
    type_defs: &[TypeDef],
    syms: &SymbolInterner,
    target: TargetTriple,
    entry_name: &str,
) -> Result<Vec<u8>, String> {
    match target {
        TargetTriple::WindowsX86_64 => build_x86_64_fljx(module, type_defs, syms, CallingConv::Win64, entry_name),
        TargetTriple::LinuxX86_64 => build_x86_64_fljx(module, type_defs, syms, CallingConv::SysV, entry_name),
        TargetTriple::LinuxAarch64 => build_aarch64_fljx(module, type_defs, syms, entry_name),
        TargetTriple::Wasm32 => Err("FLJX images are only for native targets".into()),
    }
}

fn build_rodata_const_pool(pool: &ModuleConstPool) -> Vec<u8> {
    let ns = pool.strings.len();
    let nb = pool.bigints.len();
    if ns == 0 && nb == 0 {
        return Vec::new();
    }
    let str_table_off = 16usize;
    let big_table_off = str_table_off + ns * 8;
    let mut ro = vec![0u8; big_table_off + nb * 8];
    ro[0..8].copy_from_slice(&(str_table_off as u64).to_le_bytes());
    ro[8..16].copy_from_slice(&(big_table_off as u64).to_le_bytes());
    for (i, s) in pool.strings.iter().enumerate() {
        let offset = append_string_object(&mut ro, s) as u64;
        let slot = str_table_off + i * 8;
        ro[slot..slot + 8].copy_from_slice(&offset.to_le_bytes());
    }
    for (i, b) in pool.bigints.iter().enumerate() {
        let (neg, limbs) = crate::x86_64_bigint::bigint_to_u32_limbs(b);
        let offset = crate::x86_64_bigint::append_bigint_object(&mut ro, neg, &limbs) as u64;
        let slot = big_table_off + i * 8;
        ro[slot..slot + 8].copy_from_slice(&offset.to_le_bytes());
    }
    ro.resize(ro.len().next_multiple_of(16), 0);
    ro
}

fn build_x86_64_fljx(
    module: &SsaModule,
    type_defs: &[TypeDef],
    syms: &SymbolInterner,
    cc: CallingConv,
    entry_name: &str,
) -> Result<Vec<u8>, String> {
    let (compacted, global_count) = compact_fljx_globals(module)?;
    let mut cg = X86_64Codegen::new_relocatable_runtime(cc, ConstPoolBase::default());
    let compiled = cg.compile_functions(
        compacted.functions.iter().filter(|f| f.has_body()),
        &mut NativeTypeTags::with_context(type_defs, syms),
    )?;
    let orig_entry_off = *compiled
        .func_offsets
        .get(entry_name)
        .ok_or_else(|| format!("missing eval entry `{entry_name}`"))?;
    let init_off = compacted
        .init_func
        .and_then(|id| compiled.func_id_offsets.get(&id).copied());

    let mut rodata = build_rodata_const_pool(&compiled.const_pool);
    rodata.resize(rodata.len().next_multiple_of(16), 0);

    // Collect deduplicated external runtime helpers (ConstString/ConstBigInt/LoadGlobal/StoreGlobal are local).
    let mut helper_id_to_stub: HashMap<u32, usize> = HashMap::new();
    let mut stub_ids: Vec<u32> = Vec::new();
    let mut ensure_stub = |hid: u32| -> usize {
        if let Some(&idx) = helper_id_to_stub.get(&hid) {
            idx
        } else {
            let idx = stub_ids.len();
            helper_id_to_stub.insert(hid, idx);
            stub_ids.push(hid);
            idx
        }
    };
    let mut needs_const_str = false;
    let mut needs_const_big = false;
    let mut needs_load_global = false;
    let mut needs_store_global = false;
    for fx in &compiled.runtime_fixups {
        match fx.helper {
            RuntimeHelper::ConstString => {
                needs_const_str = true;
                ensure_stub(u32::from(RuntimeHelper::AllocString.id()));
            }
            RuntimeHelper::ConstBigInt => {
                needs_const_big = true;
                ensure_stub(FLJX_HELPER_CLONE_BIGINT);
            }
            RuntimeHelper::LoadGlobal => needs_load_global = true,
            RuntimeHelper::StoreGlobal => needs_store_global = true,
            h => {
                ensure_stub(u32::from(h.id()));
            }
        }
    }

    let mut code = compiled.code;
    code.resize(code.len().next_multiple_of(16), 0x90);

    let (arg0, arg1) = match cc {
        CallingConv::Win64 => (RCX, RDX),
        CallingConv::SysV => (RDI, RSI),
    };
    let entry_off = if let Some(init_off) = init_off {
        let start = code.len();
        let stack_adj: u8 = match cc {
            CallingConv::Win64 => 40, // 2 pushes (16) + 40 = 56 -> 16B aligned + 32B Win64 shadow
            CallingConv::SysV => 8,   // 2 pushes (16) + 8 = 24 -> 16B aligned
        };
        // push r12; push r13; sub rsp, stack_adj
        code.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, stack_adj]);
        mov_rr(&mut code, R12, arg0);
        mov_rr(&mut code, R13, arg1);
        let init_disp = i32::try_from(init_off as i64 - (code.len() as i64 + 5))
            .map_err(|_| "FLJX init call out of range")?;
        code.push(0xE8);
        code.extend_from_slice(&init_disp.to_le_bytes());
        mov_rr(&mut code, arg0, R12);
        mov_rr(&mut code, arg1, R13);
        let entry_disp = i32::try_from(orig_entry_off as i64 - (code.len() as i64 + 5))
            .map_err(|_| "FLJX entry call out of range")?;
        code.push(0xE8);
        code.extend_from_slice(&entry_disp.to_le_bytes());
        // add rsp, stack_adj; pop r13; pop r12; ret
        code.extend_from_slice(&[0x48, 0x83, 0xC4, stack_adj, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);
        code.resize(code.len().next_multiple_of(16), 0x90);
        start
    } else {
        orig_entry_off
    };
    let mut ro_lea_patches: Vec<usize> = Vec::new();
    let mut stub_jmp_patches: Vec<(usize, usize)> = Vec::new();

    // ConstString(idx: arg0) -> GC-heap String allocated via rt_alloc_string(bytes_ptr, len)
    let const_str_off = if needs_const_str {
        let start = code.len();
        code.extend_from_slice(&[0x4C, 0x8D, 0x15, 0, 0, 0, 0]); // lea r10, [rip + disp_rodata]
        ro_lea_patches.push(code.len() - 4);
        mov_rm(&mut code, R11, R10, 0); // str_table_off
        add_rr(&mut code, R11, R10);
        let shl_modrm = 0xE0 | (arg0 & 7);
        code.extend_from_slice(&[0x48, 0xC1, shl_modrm, 3]); // shl arg0, 3
        add_rr(&mut code, R11, arg0);
        mov_rm(&mut code, R11, R11, 0); // str_obj_off
        add_rr(&mut code, R11, R10); // ro_str_obj
        mov_rm(&mut code, arg1, R11, 8); // len
        lea_rm(&mut code, arg0, R11, 16); // bytes_ptr
        code.push(0xE9); // jmp rel32 -> AllocString stub
        stub_jmp_patches.push((code.len(), helper_id_to_stub[&u32::from(RuntimeHelper::AllocString.id())]));
        code.extend_from_slice(&[0; 4]);
        code.resize(code.len().next_multiple_of(16), 0x90);
        Some(start)
    } else {
        None
    };

    // ConstBigInt(idx: arg0) -> GC-heap BigInt cloned via BSS_RT_TABLE[35] (rt_clone_bigint)
    let const_big_off = if needs_const_big {
        let start = code.len();
        code.extend_from_slice(&[0x4C, 0x8D, 0x15, 0, 0, 0, 0]); // lea r10, [rip + disp_rodata]
        ro_lea_patches.push(code.len() - 4);
        mov_rm(&mut code, R11, R10, 8); // big_table_off
        add_rr(&mut code, R11, R10);
        let shl_modrm = 0xE0 | (arg0 & 7);
        code.extend_from_slice(&[0x48, 0xC1, shl_modrm, 3]); // shl arg0, 3
        add_rr(&mut code, R11, arg0);
        mov_rm(&mut code, arg0, R11, 0); // big_obj_off
        add_rr(&mut code, arg0, R10); // ro_big_obj
        code.push(0xE9); // jmp rel32 -> rt_clone_bigint stub
        stub_jmp_patches.push((code.len(), helper_id_to_stub[&FLJX_HELPER_CLONE_BIGINT]));
        code.extend_from_slice(&[0; 4]);
        code.resize(code.len().next_multiple_of(16), 0x90);
        Some(start)
    } else {
        None
    };

    // LoadGlobal(id: arg0) -> loads slot `id` from this FLJX image's dedicated GC-traced globals_node at [jit_page + 16] (-16 from code[0])
    let load_global_off = if needs_load_global {
        let start = code.len();
        let disp = i32::try_from(-16i64 - (code.len() as i64 + 7))
            .map_err(|_| "FLJX globals_ptr displacement out of range")?;
        code.extend_from_slice(&[0x4C, 0x8D, 0x15]); // lea r10, [rip + disp]
        code.extend_from_slice(&disp.to_le_bytes());
        mov_rm(&mut code, R10, R10, 0); // r10 = globals_node
        let shl_modrm = 0xE0 | (arg0 & 7);
        code.extend_from_slice(&[0x48, 0xC1, shl_modrm, 3]); // shl arg0, 3
        add_rr(&mut code, R10, arg0);
        mov_rm(&mut code, RAX, R10, 24);
        code.push(0xC3);
        code.resize(code.len().next_multiple_of(16), 0x90);
        Some(start)
    } else {
        None
    };

    // StoreGlobal(id: arg0, val: arg1) -> stores slot `id` into this FLJX image's globals_node
    let store_global_off = if needs_store_global {
        let start = code.len();
        let disp = i32::try_from(-16i64 - (code.len() as i64 + 7))
            .map_err(|_| "FLJX globals_ptr displacement out of range")?;
        code.extend_from_slice(&[0x4C, 0x8D, 0x15]); // lea r10, [rip + disp]
        code.extend_from_slice(&disp.to_le_bytes());
        mov_rm(&mut code, R10, R10, 0); // r10 = globals_node
        let shl_modrm = 0xE0 | (arg0 & 7);
        code.extend_from_slice(&[0x48, 0xC1, shl_modrm, 3]); // shl arg0, 3
        add_rr(&mut code, R10, arg0);
        mov_mr(&mut code, R10, 24, arg1);
        code.push(0xC3);
        code.resize(code.len().next_multiple_of(16), 0x90);
        Some(start)
    } else {
        None
    };

    let code_len = code.len();
    let stub_count = stub_ids.len();
    let rodata_off_in_mem = code_len + stub_count * 16;

    // Patch local rodata RIP-relative displacements (exact because code + stubs + rodata are contiguous).
    for disp_off in ro_lea_patches {
        let disp = i32::try_from(rodata_off_in_mem as i64 - (disp_off as i64 + 4))
            .map_err(|_| "FLJX rodata displacement out of range")?;
        code[disp_off..disp_off + 4].copy_from_slice(&disp.to_le_bytes());
    }
    for (disp_off, stub_idx) in stub_jmp_patches {
        let target = code_len + stub_idx * 16;
        let disp = i32::try_from(target as i64 - (disp_off as i64 + 4))
            .map_err(|_| "FLJX const stub jump out of range")?;
        code[disp_off..disp_off + 4].copy_from_slice(&disp.to_le_bytes());
    }

    // Rewrite all 12-byte RuntimeFixup sites (`48 B8 <0u64> FF D0`) to `E8 <rel32> 90*7`
    // calling either the local PC-relative helper or the 16-byte runtime stub.
    for fx in &compiled.runtime_fixups {
        let target = match fx.helper {
            RuntimeHelper::ConstString => const_str_off.unwrap(),
            RuntimeHelper::ConstBigInt => const_big_off.unwrap(),
            RuntimeHelper::LoadGlobal => load_global_off.unwrap(),
            RuntimeHelper::StoreGlobal => store_global_off.unwrap(),
            h => code_len + helper_id_to_stub[&u32::from(h.id())] * 16,
        };
        let start = fx.offset.checked_sub(2).ok_or("FLJX fixup offset out of bounds")?;
        let end = fx.offset.checked_add(10).ok_or("FLJX fixup offset out of bounds")?;
        let site = code.get_mut(start..end).ok_or("FLJX fixup site out of bounds")?;
        if site[0..2] != [0x48, 0xB8] || site[10..12] != [0xFF, 0xD0] {
            return Err(format!("unexpected x86-64 runtime fixup bytes at {}", fx.offset));
        }
        let disp = i32::try_from(target as i64 - (start as i64 + 5))
            .map_err(|_| "FLJX runtime call displacement out of range")?;
        site[0] = 0xE8;
        site[1..5].copy_from_slice(&disp.to_le_bytes());
        site[5..12].fill(0x90);
    }

    pack_fljx(entry_off, &code, &rodata, &stub_ids, global_count)
}

fn build_aarch64_fljx(
    module: &SsaModule,
    type_defs: &[TypeDef],
    syms: &SymbolInterner,
    entry_name: &str,
) -> Result<Vec<u8>, String> {
    let (compacted, global_count) = compact_fljx_globals(module)?;
    let mut cg = Aarch64Codegen::new_relocatable_runtime();
    let compiled = cg.compile_functions_managed(
        compacted.functions.iter().filter(|f| f.has_body()),
        &mut NativeTypeTags::with_context(type_defs, syms),
    )?;
    let orig_entry_off = *compiled
        .func_offsets
        .get(entry_name)
        .ok_or_else(|| format!("missing eval entry `{entry_name}`"))?;
    let init_off = compacted
        .init_func
        .and_then(|id| compiled.func_id_offsets.get(&id).copied());

    let mut rodata = build_rodata_const_pool(&compiled.const_pool);
    rodata.resize(rodata.len().next_multiple_of(16), 0);

    let mut helper_id_to_stub: HashMap<u32, usize> = HashMap::new();
    let mut stub_ids: Vec<u32> = Vec::new();
    let mut ensure_stub = |hid: u32| -> usize {
        if let Some(&idx) = helper_id_to_stub.get(&hid) {
            idx
        } else {
            let idx = stub_ids.len();
            helper_id_to_stub.insert(hid, idx);
            stub_ids.push(hid);
            idx
        }
    };
    let mut needs_const_str = false;
    let mut needs_const_big = false;
    let mut needs_load_global = false;
    let mut needs_store_global = false;
    for &(_, h) in &compiled.runtime_fixups {
        match h {
            RuntimeHelper::ConstString => {
                needs_const_str = true;
                ensure_stub(u32::from(RuntimeHelper::AllocString.id()));
            }
            RuntimeHelper::ConstBigInt => {
                needs_const_big = true;
                ensure_stub(FLJX_HELPER_CLONE_BIGINT);
            }
            RuntimeHelper::LoadGlobal => needs_load_global = true,
            RuntimeHelper::StoreGlobal => needs_store_global = true,
            h => {
                ensure_stub(u32::from(h.id()));
            }
        }
    }

    let mut code = compiled.code;
    while code.len() % 16 != 0 {
        code.extend_from_slice(&0xD503_201Fu32.to_le_bytes()); // nop
    }

    let entry_off = if let Some(init_off) = init_off {
        let start = code.len();
        code.extend_from_slice(&0xA9BE_7BFDu32.to_le_bytes()); // stp x29, x30, [sp, #-32]!
        code.extend_from_slice(&0xA901_53F3u32.to_le_bytes()); // stp x19, x20, [sp, #16]
        code.extend_from_slice(&0xAA00_03F3u32.to_le_bytes()); // mov x19, x0
        code.extend_from_slice(&0xAA01_03F4u32.to_le_bytes()); // mov x20, x1
        let init_delta = (init_off as i64 - code.len() as i64) / 4;
        if !(-(1 << 25)..(1 << 25)).contains(&init_delta) {
            return Err("FLJX AArch64 init branch out of range".into());
        }
        code.extend_from_slice(&(0x9400_0000u32 | ((init_delta as u32) & 0x03FF_FFFF)).to_le_bytes());
        code.extend_from_slice(&0xAA13_03E0u32.to_le_bytes()); // mov x0, x19
        code.extend_from_slice(&0xAA14_03E1u32.to_le_bytes()); // mov x1, x20
        let entry_delta = (orig_entry_off as i64 - code.len() as i64) / 4;
        if !(-(1 << 25)..(1 << 25)).contains(&entry_delta) {
            return Err("FLJX AArch64 entry branch out of range".into());
        }
        code.extend_from_slice(&(0x9400_0000u32 | ((entry_delta as u32) & 0x03FF_FFFF)).to_le_bytes());
        code.extend_from_slice(&0xA941_53F3u32.to_le_bytes()); // ldp x19, x20, [sp, #16]
        code.extend_from_slice(&0xA8C2_7BFDu32.to_le_bytes()); // ldp x29, x30, [sp], #32
        code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
        while code.len() % 16 != 0 {
            code.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
        }
        start
    } else {
        orig_entry_off
    };

    let encode_a64_adr_x10 = |delta: i64| -> Result<u32, String> {
        if !(-(1 << 20)..(1 << 20)).contains(&delta) {
            return Err("AArch64 FLJX ADR offset out of range".into());
        }
        let imm = delta as u32;
        let immlo = imm & 3;
        let immhi = (imm >> 2) & 0x7FFFF;
        Ok(0x1000_000A | (immlo << 29) | (immhi << 5))
    };

    let mut ro_adr_patches: Vec<usize> = Vec::new();
    let mut stub_b_patches: Vec<(usize, usize)> = Vec::new();

    // ConstString(idx: x0) -> tail-branch to rt_alloc_string(bytes_ptr: x0, len: x1)
    let const_str_off = if needs_const_str {
        let start = code.len();
        ro_adr_patches.push(code.len());
        code.extend_from_slice(&0x1000_000Au32.to_le_bytes()); // adr x10, #rodata
        code.extend_from_slice(&0xF940_014Bu32.to_le_bytes()); // ldr x11, [x10, #0]
        code.extend_from_slice(&0x8B0A_016Bu32.to_le_bytes()); // add x11, x11, x10
        code.extend_from_slice(&0xD37D_F000u32.to_le_bytes()); // lsl x0, x0, #3
        code.extend_from_slice(&0x8B00_016Bu32.to_le_bytes()); // add x11, x11, x0
        code.extend_from_slice(&0xF940_016Bu32.to_le_bytes()); // ldr x11, [x11]
        code.extend_from_slice(&0x8B0A_016Bu32.to_le_bytes()); // add x11, x11, x10 (ro_str_obj)
        code.extend_from_slice(&0xF940_0561u32.to_le_bytes()); // ldr x1, [x11, #8] (len)
        code.extend_from_slice(&0x9100_4160u32.to_le_bytes()); // add x0, x11, #16 (bytes_ptr)
        stub_b_patches.push((code.len(), helper_id_to_stub[&u32::from(RuntimeHelper::AllocString.id())]));
        code.extend_from_slice(&0x1400_0000u32.to_le_bytes()); // b #alloc_str_stub
        Some(start)
    } else {
        None
    };

    // ConstBigInt(idx: x0) -> tail-branch to rt_clone_bigint(ro_big_obj: x0)
    let const_big_off = if needs_const_big {
        let start = code.len();
        ro_adr_patches.push(code.len());
        code.extend_from_slice(&0x1000_000Au32.to_le_bytes()); // adr x10, #rodata
        code.extend_from_slice(&0xF940_054Bu32.to_le_bytes()); // ldr x11, [x10, #8]
        code.extend_from_slice(&0x8B0A_016Bu32.to_le_bytes()); // add x11, x11, x10
        code.extend_from_slice(&0xD37D_F000u32.to_le_bytes()); // lsl x0, x0, #3
        code.extend_from_slice(&0x8B00_016Bu32.to_le_bytes()); // add x11, x11, x0
        code.extend_from_slice(&0xF940_0160u32.to_le_bytes()); // ldr x0, [x11]
        code.extend_from_slice(&0x8B0A_0000u32.to_le_bytes()); // add x0, x0, x10 (ro_big_obj)
        stub_b_patches.push((code.len(), helper_id_to_stub[&FLJX_HELPER_CLONE_BIGINT]));
        code.extend_from_slice(&0x1400_0000u32.to_le_bytes()); // b #clone_big_stub
        Some(start)
    } else {
        None
    };

    // LoadGlobal(id: x0) -> loads slot `id` from [jit_page + 16] (-16 from code[0])
    let load_global_off = if needs_load_global {
        let start = code.len();
        let adr = encode_a64_adr_x10(-16i64 - start as i64)?;
        code.extend_from_slice(&adr.to_le_bytes());
        code.extend_from_slice(&0xF940_014Au32.to_le_bytes()); // ldr x10, [x10]
        code.extend_from_slice(&0xD37D_F000u32.to_le_bytes()); // lsl x0, x0, #3
        code.extend_from_slice(&0x8B00_014Au32.to_le_bytes()); // add x10, x10, x0
        code.extend_from_slice(&0xF940_0D40u32.to_le_bytes()); // ldr x0, [x10, #24]
        code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
        Some(start)
    } else {
        None
    };

    // StoreGlobal(id: x0, val: x1) -> stores slot `id` into [jit_page + 16]
    let store_global_off = if needs_store_global {
        let start = code.len();
        let adr = encode_a64_adr_x10(-16i64 - start as i64)?;
        code.extend_from_slice(&adr.to_le_bytes());
        code.extend_from_slice(&0xF940_014Au32.to_le_bytes()); // ldr x10, [x10]
        code.extend_from_slice(&0xD37D_F000u32.to_le_bytes()); // lsl x0, x0, #3
        code.extend_from_slice(&0x8B00_014Au32.to_le_bytes()); // add x10, x10, x0
        code.extend_from_slice(&0xF900_0D41u32.to_le_bytes()); // str x1, [x10, #24]
        code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
        Some(start)
    } else {
        None
    };

    while code.len() % 16 != 0 {
        code.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
    }

    let code_len = code.len();
    let stub_count = stub_ids.len();
    let rodata_off_in_mem = code_len + stub_count * 16;

    for adr_off in ro_adr_patches {
        let insn = encode_a64_adr_x10(rodata_off_in_mem as i64 - adr_off as i64)?;
        code[adr_off..adr_off + 4].copy_from_slice(&insn.to_le_bytes());
    }
    for (b_off, stub_idx) in stub_b_patches {
        let target = code_len + stub_idx * 16;
        let delta_words = (target as i64 - b_off as i64) >> 2;
        if !(-(1 << 25)..(1 << 25)).contains(&delta_words) {
            return Err("AArch64 FLJX B displacement out of range".into());
        }
        let b_insn = 0x1400_0000u32 | ((delta_words as u32) & 0x03FF_FFFF);
        code[b_off..b_off + 4].copy_from_slice(&b_insn.to_le_bytes());
    }

    for &(call_off, h) in &compiled.runtime_fixups {
        let target = match h {
            RuntimeHelper::ConstString => const_str_off.unwrap(),
            RuntimeHelper::ConstBigInt => const_big_off.unwrap(),
            RuntimeHelper::LoadGlobal => load_global_off.unwrap(),
            RuntimeHelper::StoreGlobal => store_global_off.unwrap(),
            h => code_len + helper_id_to_stub[&u32::from(h.id())] * 16,
        };
        let delta_words = (target as i64 - call_off as i64) >> 2;
        if !(-(1 << 25)..(1 << 25)).contains(&delta_words) {
            return Err("AArch64 FLJX BL displacement out of range".into());
        }
        let bl = 0x9400_0000u32 | ((delta_words as u32) & 0x03FF_FFFF);
        code[call_off..call_off + 4].copy_from_slice(&bl.to_le_bytes());
    }

    pack_fljx(entry_off, &code, &rodata, &stub_ids, global_count)
}

fn pack_fljx(
    entry_off: usize,
    code: &[u8],
    rodata: &[u8],
    stub_ids: &[u32],
    global_count: u32,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(24 + code.len() + rodata.len() + stub_ids.len() * 4);
    out.extend_from_slice(&FLJX_MAGIC.to_le_bytes());
    out.extend_from_slice(&(entry_off as u32).to_le_bytes());
    out.extend_from_slice(&(code.len() as u32).to_le_bytes());
    out.extend_from_slice(&(rodata.len() as u32).to_le_bytes());
    out.extend_from_slice(&(stub_ids.len() as u32).to_le_bytes());
    out.extend_from_slice(&global_count.to_le_bytes());
    out.extend_from_slice(code);
    out.extend_from_slice(rodata);
    for &id in stub_ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    Ok(out)
}
