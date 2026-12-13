pub mod aarch64;
mod aarch64_bigint;
pub mod aarch64_rt;
mod debug_locations;
pub mod dwarf;
pub mod elf;
pub mod eval_image;
pub mod jit;
pub mod linker;
pub mod linux_rt;
pub mod llvm_ir;
pub mod pe;
pub mod regalloc;
pub mod runtime_abi;
pub mod trampolines;
pub mod wasm;
pub mod windows_rt;
pub mod x86_64;
mod x86_64_bigint;

pub use aarch64::{Aarch64Codegen, CompiledAarch64};
pub use debug_locations::DebugSources;
pub use elf::{Elf64Info, build_elf64_executable, build_elf64_executable_full, verify_elf64};
pub use jit::{HostCompiledImage, JitModule, RuntimeInstrumentation};
pub use linker::{LinkConfig, LinkedImage, PrivateLinker, is_shared_runtime_global};
pub use linux_rt::{StandaloneElfOutput, build_standalone_linux_elf};
pub use llvm_ir::emit_llvm_ir;
pub use pe::build_pe64_executable;
pub use regalloc::{Location, RegAllocResult, linear_scan_alloc};
pub use runtime_abi::{
    CaptureEntryRaw, ConstPoolBase, GcShadowFrame, ModuleConstPool, NativeTrapCode, RestorePlan,
    RuntimeSymbols, SavedRegs,
};
pub use trampolines::TrampolineOffsets;
pub use wasm::{emit_wasm, emit_wasm_object};
pub use x86_64::{CallingConv, CompiledX86_64, X86_64Codegen};
