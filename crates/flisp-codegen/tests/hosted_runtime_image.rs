#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]

use flisp_codegen::runtime_abi::{RuntimeHelper, RuntimeSymbols};
use flisp_codegen::{CompiledX86_64, ConstPoolBase, JitModule, RestorePlan, SavedRegs};
use flisp_common::{EffectSet, OriginId};
use flisp_ir::{
    BasicBlock, BindingId, BlockId, EntryConvention, FuncId, InstOp, IntWidth, Intrinsic,
    NativeTypeTags, SsaFunction, SsaInst, SsaModule, Terminator, Type, ValueId,
};
use std::cell::Cell;

fn compile_image() -> CompiledX86_64 {
    let int = Type::Int(IntWidth::I64);
    let (lhs, rhs, result) = (ValueId(0), ValueId(1), ValueId(2));
    let module = SsaModule {
        name: "hosted-image".into(),
        descriptors: vec![],
        functions: vec![SsaFunction {
            id: FuncId(0),
            binding_id: BindingId(0),
            name: "sum".into(),
            params: vec![(lhs, int.clone()), (rhs, int.clone())],
            param_names: vec!["lhs".into(), "rhs".into()],
            ret_ty: int.clone(),
            effects: EffectSet::PURE,
            entry_conv: EntryConvention::TypedNative,
            blocks: vec![BasicBlock {
                id: BlockId(0),
                params: vec![],
                insts: vec![SsaInst {
                    result,
                    ty: int,
                    op: InstOp::Intrinsic { op: Intrinsic::CheckedMul, args: vec![lhs, rhs] },
                    effect: EffectSet::PURE,
                    origin: OriginId::DUMMY,
                }],
                term: Terminator::Return(result),
            }],
            next_value: 3,
            is_exported: false,
            is_closure_fn: false,
            optional_payload_params: vec![],
            vectorizable_loops: vec![],
            vector_idioms: vec![],
        }],
        entry_func: Some(FuncId(0)),
        init_func: None,
    };
    JitModule::compile_runtime_image(&module, ConstPoolBase::default(), &mut NativeTypeTags::default(), Default::default())
        .unwrap()
}

thread_local! {
    static POPPED_DELIMITER: Cell<Option<u64>> = const { Cell::new(None) };
}

extern "C" fn try_push(_: *const SavedRegs, _: u64, _: u64) {}
extern "C" fn try_pop() {}
extern "C" fn delim_push(_: u64) -> u64 { 71 }
extern "C" fn delim_pop(id: u64) { POPPED_DELIMITER.set(Some(id)); }
extern "C" fn raise(_: u64) -> *const RestorePlan { std::process::abort() }
extern "C" fn raise_trap(_: u64, _: u64, _: u64) -> *const RestorePlan { std::process::abort() }
extern "C" fn callcc_capture(_: *const SavedRegs, _: u32, _: u64, _: *mut u64) -> u64 {
    std::process::abort()
}
extern "C" fn cont_prepare_invoke(_: u64, _: u64) -> *const RestorePlan { std::process::abort() }
extern "C" fn set_top_error(_: u64) { std::process::abort(); }

unsafe fn operands(op: u64, arity: u64, args: *const u64, extra: u64) -> Option<[u64; 2]> {
    let expected_extra = flisp_ir::native_type_tag(&Type::Int(IntWidth::I64));
    if (op, arity, extra) != (Intrinsic::CheckedMul as u64, 2, expected_extra) {
        return None;
    }
    Some(unsafe { args.cast::<[u64; 2]>().read() })
}

type IntrinsicHelper = unsafe extern "C" fn(u64, u64, *const u64, u64) -> u64;

unsafe extern "C" fn sum(op: u64, arity: u64, args: *const u64, extra: u64) -> u64 {
    unsafe { operands(op, arity, args, extra) }.map_or(0, |[a, b]| a.saturating_add(b))
}

unsafe extern "C" fn product(op: u64, arity: u64, args: *const u64, extra: u64) -> u64 {
    unsafe { operands(op, arity, args, extra) }.map_or(0, |[a, b]| a.saturating_mul(b))
}

fn runtime_symbols(intrinsic: IntrinsicHelper) -> RuntimeSymbols {
    RuntimeSymbols {
        rt_try_push: try_push as *const () as usize,
        rt_try_pop: try_pop as *const () as usize,
        rt_delim_push: delim_push as *const () as usize,
        rt_delim_pop: delim_pop as *const () as usize,
        rt_raise: raise as *const () as usize,
        rt_raise_trap: raise_trap as *const () as usize,
        rt_callcc_capture: callcc_capture as *const () as usize,
        rt_cont_prepare_invoke: cont_prepare_invoke as *const () as usize,
        rt_set_top_error: set_top_error as *const () as usize,
        rt_intrinsic: intrinsic as *const () as usize,
        ..RuntimeSymbols::default()
    }
}

#[test]
fn hosted_image_binds_intrinsics_and_trampolines_at_install_time() {
    let image = compile_image();
    let intrinsic = image.runtime_fixups.iter().find(|fixup| fixup.helper == RuntimeHelper::Intrinsic).unwrap();
    assert_eq!(image.code[intrinsic.offset..intrinsic.offset + 4], [0; 4]);
    for (helper, expected) in [(sum as IntrinsicHelper, 8), (product as IntrinsicHelper, 15)] {
        let jit = JitModule::from_runtime_image(image.clone(), &runtime_symbols(helper)).unwrap();
        let entry = jit.fn_ptr("sum").unwrap();
        assert_eq!(unsafe { jit.call_top_level(entry, 3, 5) }, expected);
        assert_eq!(POPPED_DELIMITER.take(), Some(71));
        let code = jit.machine_code();
        let next = intrinsic.offset + 4;
        let disp = i32::from_le_bytes(code[intrinsic.offset..next].try_into().unwrap());
        let slot = next.checked_add_signed(disp as isize).unwrap();
        assert!(slot >= image.code.len() && slot.is_multiple_of(8));
        assert_eq!(&code[slot..slot + 8], &(helper as *const () as u64).to_le_bytes());
    }
}

#[test]
fn hosted_image_rejects_malformed_runtime_fixups() {
    let image = compile_image();
    let syms = runtime_symbols(sum);
    let rejected = |image, syms: &RuntimeSymbols, expected: &str| {
        let error = JitModule::from_runtime_image(image, syms).err().expect("installed a malformed image");
        assert!(error.contains(expected), "{error}");
    };

    let mut out_of_bounds = image.clone();
    out_of_bounds.runtime_fixups[0].offset = usize::MAX;
    rejected(out_of_bounds, &syms, "out of bounds");

    let mut duplicate = image.clone();
    duplicate.runtime_fixups[1] = duplicate.runtime_fixups[0];
    rejected(duplicate, &syms, "overlapping");

    let mut wrong_opcode = image.clone();
    wrong_opcode.code[image.runtime_fixups[0].offset - 2] = 0x90;
    rejected(wrong_opcode, &syms, "expected call [rip");

    let mut resolved_early = image.clone();
    resolved_early.code[image.runtime_fixups[0].offset] = 1;
    rejected(resolved_early, &syms, "zero disp32");

    rejected(image, &RuntimeSymbols { rt_intrinsic: 0, ..syms }, "missing native runtime helper Intrinsic");
}
