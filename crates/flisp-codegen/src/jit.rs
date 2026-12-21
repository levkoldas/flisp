#[cfg(target_arch = "aarch64")]
use crate::aarch64::{Aarch64Codegen, CompiledAarch64};
use crate::debug_locations::CodeLocations;
use crate::runtime_abi::{ConstPoolBase, ModuleConstPool, RuntimeSymbols};
use crate::trampolines::TrampolineOffsets;
#[cfg(not(target_arch = "aarch64"))]
use crate::x86_64::{CallingConv, CompiledX86_64, X86_64Codegen, patch_runtime_call};
use flisp_common::OriginId;
use flisp_ir::{NativeTypeTags, SsaModule};
use std::collections::HashMap;

#[derive(Clone, Copy, Default)]
pub struct RuntimeInstrumentation {
    pub allocations: bool,
    pub frames: bool,
}

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(
        lp_address: *mut u8,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut u8;
    fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old_protect: *mut u32) -> i32;
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn FlushInstructionCache(process: *mut std::ffi::c_void, addr: *const u8, size: usize) -> i32;
    fn VirtualFree(lp_address: *mut u8, dw_size: usize, dw_free_type: u32) -> i32;
}

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        addr: *mut u8,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut u8;
    fn mprotect(addr: *mut u8, length: usize, prot: i32) -> i32;
    fn munmap(addr: *mut u8, length: usize) -> i32;
}

/// Installed native code and the metadata needed to run it, with no second copy
/// of its machine code retained in the Rust heap.
pub struct JitModule {
    mem: *mut u8,
    size: usize,
    func_offsets: HashMap<String, usize>,
    trampolines: TrampolineOffsets,
    locations: Option<CodeLocations>,
    const_pool: ModuleConstPool,
}

// Machine code pages are immutable after compilation and safe to execute concurrently.
unsafe impl Send for JitModule {}
unsafe impl Sync for JitModule {}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) const HOST_CALLING_CONV: CallingConv =
    if cfg!(windows) { CallingConv::Win64 } else { CallingConv::SysV };

#[cfg(target_arch = "aarch64")]
pub type HostCompiledImage = CompiledAarch64;
#[cfg(not(target_arch = "aarch64"))]
pub type HostCompiledImage = CompiledX86_64;

impl JitModule {
    /// Compile a pure/standalone `SsaModule` without runtime hooks (used by numeric/SIMD tests & benchmarks).
    pub fn compile(module: &SsaModule) -> Result<Self, String> {
        #[cfg(target_arch = "aarch64")]
        {
            let mut cg = Aarch64Codegen::new();
            let compiled = cg.compile_module(module);
            return Self::from_aarch64(compiled, None);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut cg = X86_64Codegen::new(HOST_CALLING_CONV).for_host();
            let compiled = cg.compile_functions(module.functions.iter(), &mut NativeTypeTags::default())?;
            Self::from_compiled(compiled, None)
        }
    }

    /// Compile a 100%-native `SsaModule` linked directly against host `RuntimeSymbols`
    /// (supporting GC, closures, records, sums, exceptions, continuations, `vau`, and native `eval`!).
    pub fn compile_with_runtime(
        module: &SsaModule,
        syms: RuntimeSymbols,
        const_base: ConstPoolBase,
        type_tags: &mut NativeTypeTags,
        instrumentation: RuntimeInstrumentation,
    ) -> Result<Self, String> {
        #[cfg(target_arch = "aarch64")]
        {
            let compiled = Self::compile_runtime_image(module, const_base, type_tags, instrumentation)?;
            return Self::from_aarch64(compiled, Some(&syms));
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let cg = X86_64Codegen::new_hosted(HOST_CALLING_CONV, const_base, instrumentation.allocations).for_host();
            let compiled = Self::compile_hosted_x86(cg, module, type_tags, instrumentation.frames)?;
            Self::from_compiled(compiled, Some(&syms))
        }
    }

    /// Emit a hosted image with symbolic runtime imports and no host addresses.
    pub fn compile_runtime_image(
        module: &SsaModule,
        const_base: ConstPoolBase,
        type_tags: &mut NativeTypeTags,
        instrumentation: RuntimeInstrumentation,
    ) -> Result<HostCompiledImage, String> {
        #[cfg(target_arch = "aarch64")]
        {
            let mut cg = Aarch64Codegen::new_hosted_relocatable(const_base, instrumentation.allocations);
            if instrumentation.frames {
                cg.collect_debug_locations();
            }
            return cg.compile_functions_managed(module.functions.iter(), type_tags);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let cg = X86_64Codegen::new_hosted(HOST_CALLING_CONV, const_base, instrumentation.allocations);
            Self::compile_hosted_x86(cg, module, type_tags, instrumentation.frames)
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn compile_hosted_x86(
        mut cg: X86_64Codegen, module: &SsaModule, type_tags: &mut NativeTypeTags, frames: bool,
    ) -> Result<CompiledX86_64, String> {
        if frames {
            cg.collect_debug_locations();
        }
        cg.compile_functions(module.functions.iter(), type_tags)
    }

    /// Install a hosted image emitted for this host ABI, resolving its runtime imports.
    /// The image must be trusted machine code; relocation checks are not code verification.
    pub fn from_runtime_image(compiled: HostCompiledImage, syms: &RuntimeSymbols) -> Result<Self, String> {
        #[cfg(target_arch = "aarch64")]
        {
            if !compiled.direct_relocations.is_empty() || compiled.runtime_fixups.is_empty() {
                return Err("expected a hosted AArch64 image with resolved local branches and runtime fixups".into());
            }
            let tramp = compiled.trampolines;
            let valid_offset = |offset: &usize| *offset < compiled.code.len() && offset.is_multiple_of(4);
            if !compiled.func_offsets.values().all(valid_offset)
                || ![
                    tramp.longjmp_or_restore, tramp.exec_restore, tramp.with_delimiter, tramp.call_cc,
                    tramp.invoke_cont, tramp.try_enter, tramp.raise, tramp.raise_trap, tramp.top_level_call,
                ].iter().all(valid_offset)
            {
                return Err("native AArch64 image entry offset is out of bounds or unaligned".into());
            }
            return Self::from_aarch64(compiled, Some(syms));
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            if !compiled.direct_relocations.is_empty() || compiled.runtime_fixups.is_empty() {
                return Err("expected a hosted native image with resolved local branches and runtime fixups".into());
            }
            let tramp = compiled.trampolines;
            let valid_offset = |offset: &usize| *offset < compiled.code.len();
            if !compiled.func_offsets.values().all(valid_offset)
                || ![
                    tramp.longjmp_or_restore, tramp.exec_restore, tramp.with_delimiter, tramp.call_cc,
                    tramp.invoke_cont, tramp.try_enter, tramp.raise, tramp.raise_trap, tramp.top_level_call,
                ].iter().all(valid_offset)
            {
                return Err("native image entry offset is out of bounds".into());
            }
            let mut compiled = compiled;
            if tramp.longjmp_or_restore < 4 || compiled.code[..4] != [0; 4] {
                return Err("invalid native image CPU feature slot".into());
            }
            compiled.code[0] = crate::x86_64::cpu::host_features();
            Self::from_compiled(compiled, Some(syms))
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn from_aarch64(compiled: CompiledAarch64, syms: Option<&RuntimeSymbols>) -> Result<Self, String> {
        // Deduplicate trailing 16-byte veneer stubs (`ldr x16, #8; br x16; .quad target`) per unique RuntimeHelper.
        let mut unique_helpers: Vec<RuntimeHelper> = Vec::new();
        let mut helper_stub_idx: HashMap<RuntimeHelper, usize> = HashMap::new();
        if syms.is_some() {
            for &(_, helper) in &compiled.runtime_fixups {
                if !helper_stub_idx.contains_key(&helper) {
                    let idx = unique_helpers.len();
                    helper_stub_idx.insert(helper, idx);
                    unique_helpers.push(helper);
                }
            }
        }
        let code_len = compiled.code.len();
        let total_size = code_len + unique_helpers.len() * 16;
        let mem = allocate_writable_code(total_size.max(1))?;
        let buf = unsafe { std::slice::from_raw_parts_mut(mem, total_size) };
        buf[..code_len].copy_from_slice(&compiled.code);
        let installed = if let Some(syms) = syms {
            let mut ok = Ok(());
            for (idx, helper) in unique_helpers.iter().enumerate() {
                let target_addr = helper.address(syms) as u64;
                if target_addr == 0 {
                    ok = Err(format!("missing AArch64 runtime symbol for {helper:?}"));
                    break;
                }
                let stub_off = code_len + idx * 16;
                // Emit 16-byte veneer: ldr x16, #8; br x16; .quad target_addr
                buf[stub_off..stub_off + 4].copy_from_slice(&0x5800_0050u32.to_le_bytes());
                buf[stub_off + 4..stub_off + 8].copy_from_slice(&0xD61F_0200u32.to_le_bytes());
                buf[stub_off + 8..stub_off + 16].copy_from_slice(&target_addr.to_le_bytes());
            }
            if ok.is_ok() {
                for &(site, helper) in &compiled.runtime_fixups {
                    if site + 4 > code_len || !site.is_multiple_of(4) {
                        ok = Err("AArch64 runtime fixup offset out of bounds or unaligned".into());
                        break;
                    }
                    let stub_off = code_len + helper_stub_idx[&helper] * 16;
                    let delta_words = (stub_off as i64 - site as i64) / 4;
                    if !(-(1i64 << 25)..(1i64 << 25)).contains(&delta_words) {
                        ok = Err("AArch64 BL runtime fixup exceeds ±128 MiB branch range".into());
                        break;
                    }
                    let bl = 0x9400_0000u32 | ((delta_words as u32) & 0x03FF_FFFF);
                    buf[site..site + 4].copy_from_slice(&bl.to_le_bytes());
                }
            }
            ok.and_then(|()| seal_executable_code(mem, total_size.max(1)))
        } else {
            seal_executable_code(mem, total_size.max(1))
        };
        if let Err(error) = installed {
            free_exec_mem(mem, total_size.max(1));
            return Err(error);
        }
        Ok(Self {
            mem,
            size: total_size,
            func_offsets: compiled.func_offsets,
            trampolines: compiled.trampolines,
            locations: compiled.locations,
            const_pool: compiled.const_pool,
        })
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn from_compiled(compiled: CompiledX86_64, syms: Option<&RuntimeSymbols>) -> Result<Self, String> {
        let mut imports = 0u64;
        for fx in &compiled.runtime_fixups {
            imports |= 1u64 << fx.helper.id();
        }
        let code_len = compiled.code.len();
        let table = code_len.next_multiple_of(8);
        let size = if imports == 0 { code_len } else { table + imports.count_ones() as usize * 8 };
        let mem = allocate_writable_code(size.max(1))?;
        let buf = unsafe { std::slice::from_raw_parts_mut(mem, size) };
        let (code, data) = buf.split_at_mut(code_len);
        code.copy_from_slice(&compiled.code);
        let installed = (|| {
            let mut previous_end = 0;
            let mut bound = 0u64;
            for fx in &compiled.runtime_fixups {
                let bit = 1u64 << fx.helper.id();
                let slot = table + (imports & (bit - 1)).count_ones() as usize * 8;
                if fx.offset < previous_end + 2 {
                    return Err("overlapping or out-of-order runtime call sites".into());
                }
                patch_runtime_call(code, 0, fx.offset, slot, true)?;
                previous_end = fx.offset + 4;
                if bound & bit == 0 {
                    let address = fx.helper.address(syms.ok_or("missing runtime symbol table")?);
                    if address == 0 {
                        return Err(format!("missing native runtime helper {:?}", fx.helper));
                    }
                    let start = slot - code_len;
                    data[start..start + 8].copy_from_slice(&(address as u64).to_le_bytes());
                    bound |= bit;
                }
            }
            seal_executable_code(mem, size.max(1))
        })();
        if let Err(error) = installed {
            free_exec_mem(mem, size.max(1));
            return Err(error);
        }
        Ok(Self {
            mem,
            size,
            func_offsets: compiled.func_offsets,
            trampolines: compiled.trampolines,
            locations: compiled.locations,
            const_pool: compiled.const_pool,
        })
    }

    pub fn trampolines(&self) -> TrampolineOffsets {
        self.trampolines
    }

    pub fn code_base(&self) -> *const u8 {
        self.mem
    }

    pub fn machine_code(&self) -> &[u8] {
        // The installed mapping is immutable, readable, and lives as long as self.
        unsafe { std::slice::from_raw_parts(self.mem, self.size) }
    }

    pub fn take_const_pool(&mut self) -> ModuleConstPool {
        std::mem::take(&mut self.const_pool)
    }

    /// Map a machine PC to the physical function and provenance of the emitted instruction.
    pub fn debug_frame(&self, pc: usize) -> Option<(&str, OriginId)> {
        let offset = pc.checked_sub(self.mem as usize)?;
        self.locations.as_ref()?.frame_at(offset)
    }

    /// Invoke any native function pointer safely through `top_level_call` trampoline,
    /// catching uncaught raises / traps and setting up a root continuation delimiter!
    pub unsafe fn call_top_level(&self, fn_ptr: *const u8, arg0: u64, arg1: u64) -> u64 {
        let top_ptr = unsafe { self.mem.add(self.trampolines.top_level_call) };
        let f: extern "C" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(top_ptr) };
        f(fn_ptr as u64, arg0, arg1)
    }

    pub fn fn_ptr(&self, name: &str) -> Option<*const u8> {
        let &off = self.func_offsets.get(name)?;
        if off >= self.size {
            return None;
        }
        Some(unsafe { self.mem.add(off) })
    }

    /// Call a 0-arg native function `() -> i64`.
    pub unsafe fn call_0_i64(&self, name: &str) -> Option<i64> {
        let ptr = self.fn_ptr(name)?;
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(ptr) };
        Some(f())
    }

    /// Call a 1-arg native function `(i64) -> i64`.
    pub unsafe fn call_1_i64(&self, name: &str, a: i64) -> Option<i64> {
        let ptr = self.fn_ptr(name)?;
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        Some(f(a))
    }

    /// Call a 2-arg native function `(i64, i64) -> i64`.
    pub unsafe fn call_2_i64(&self, name: &str, a: i64, b: i64) -> Option<i64> {
        let ptr = self.fn_ptr(name)?;
        let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        Some(f(a, b))
    }

    /// Call a 2-arg native function `(u64, u64) -> u64`.
    pub unsafe fn call_2_u64(&self, name: &str, a: u64, b: u64) -> Option<u64> {
        let ptr = self.fn_ptr(name)?;
        let f: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(ptr) };
        Some(f(a, b))
    }

    /// Call a Typed Native Entry slice kernel `(ReadSlice U64) -> U64`,
    /// passing `(data_ptr: *const u64, len: usize)` directly in registers!
    pub unsafe fn call_slice_u64_to_u64(&self, name: &str, slice: &[u64]) -> Option<u64> {
        let ptr = self.fn_ptr(name)?;
        let f: extern "C" fn(*const u64, usize) -> u64 = unsafe { std::mem::transmute(ptr) };
        Some(f(slice.as_ptr(), slice.len()))
    }

    /// Call a Typed Native Entry byte-slice kernel `(ReadSlice U8) -> U64`.
    pub unsafe fn call_slice_u8_to_u64(&self, name: &str, slice: &[u8]) -> Option<u64> {
        let ptr = self.fn_ptr(name)?;
        let f: extern "C" fn(*const u8, usize) -> u64 = unsafe { std::mem::transmute(ptr) };
        Some(f(slice.as_ptr(), slice.len()))
    }

    /// Call a Typed Native Entry byte-slice kernel `(ReadSlice U8) U8 -> U64`.
    pub unsafe fn call_slice_u8_u8_to_u64(&self, name: &str, slice: &[u8], needle: u8) -> Option<u64> {
        let ptr = self.fn_ptr(name)?;
        let f: extern "C" fn(*const u8, usize, u8) -> u64 = unsafe { std::mem::transmute(ptr) };
        Some(f(slice.as_ptr(), slice.len(), needle))
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn install_test_kernel(code: Vec<u8>, entry: usize) -> JitModule {
    let image = CompiledX86_64::from_runtime_parts(
        code, HashMap::from([("kernel".into(), entry)]), Vec::new(),
        TrampolineOffsets::default(), ModuleConstPool::default(),
    );
    JitModule::from_compiled(image, None).unwrap()
}

impl Drop for JitModule {
    fn drop(&mut self) {
        free_exec_mem(self.mem, self.size.max(1));
    }
}

#[cfg(windows)]
fn allocate_writable_code(size: usize) -> Result<*mut u8, String> {
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_READWRITE: u32 = 0x04;
    let ptr = unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_COMMIT_RESERVE, PAGE_READWRITE) };
    if ptr.is_null() {
        Err(format!("VirtualAlloc for native code: {}", std::io::Error::last_os_error()))
    } else {
        Ok(ptr)
    }
}

#[cfg(windows)]
fn seal_executable_code(ptr: *mut u8, size: usize) -> Result<(), String> {
    const PAGE_EXECUTE_READ: u32 = 0x20;
    let mut previous = 0;
    if unsafe { VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &mut previous) } == 0 {
        return Err(format!("VirtualProtect for native code: {}", std::io::Error::last_os_error()));
    }
    if unsafe { FlushInstructionCache(GetCurrentProcess(), ptr, size) } == 0 {
        return Err(format!("FlushInstructionCache for native code: {}", std::io::Error::last_os_error()));
    }
    Ok(())
}

#[cfg(windows)]
fn free_exec_mem(ptr: *mut u8, _size: usize) {
    const MEM_RELEASE: u32 = 0x8000;
    if !ptr.is_null() {
        unsafe {
            VirtualFree(ptr, 0, MEM_RELEASE);
        }
    }
}

#[cfg(unix)]
fn allocate_writable_code(size: usize) -> Result<*mut u8, String> {
    const PROT_READ_WRITE: i32 = 3;
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    const MAP_PRIVATE_ANONYMOUS: i32 = 0x1002; // MAP_PRIVATE (0x02) | MAP_ANON (0x1000)
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    )))]
    const MAP_PRIVATE_ANONYMOUS: i32 = 0x22; // MAP_PRIVATE (0x02) | MAP_ANONYMOUS (0x20)
    let ptr = unsafe { mmap(std::ptr::null_mut(), size, PROT_READ_WRITE, MAP_PRIVATE_ANONYMOUS, -1, 0) };
    if (ptr as isize) == -1 {
        Err(format!("mmap for native code: {}", std::io::Error::last_os_error()))
    } else {
        Ok(ptr)
    }
}

#[cfg(unix)]
fn seal_executable_code(ptr: *mut u8, size: usize) -> Result<(), String> {
    const PROT_READ_EXEC: i32 = 5;
    if unsafe { mprotect(ptr, size, PROT_READ_EXEC) } != 0 {
        return Err(format!("mprotect for native code: {}", std::io::Error::last_os_error()));
    }
    #[cfg(target_arch = "aarch64")]
    {
        // Flush AArch64 split D-cache / I-cache for newly sealed JIT pages.
        unsafe extern "C" {
            fn __clear_cache(start: *mut u8, end: *mut u8);
        }
        unsafe {
            __clear_cache(ptr, ptr.add(size));
        }
    }
    Ok(())
}

#[cfg(unix)]
fn free_exec_mem(ptr: *mut u8, size: usize) {
    if !ptr.is_null() {
        unsafe {
            munmap(ptr, size);
        }
    }
}
