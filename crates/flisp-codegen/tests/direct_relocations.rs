use flisp_codegen::x86_64::DirectRelocKind::{Call, Jump};
use flisp_codegen::{Aarch64Codegen, CallingConv, JitModule, X86_64Codegen};
use flisp_common::{EffectSet, OriginId};
use flisp_ir::{
    BasicBlock, BindingId, BlockId, EntryConvention, FuncId, InstOp, IntWidth, SsaConst,
    SsaFunction, SsaInst, SsaModule, Terminator, Type, ValueId,
};
use std::collections::HashSet;

const CALLER: FuncId = FuncId(0);
const CALLEE: FuncId = FuncId(1);

fn module(param_ty: Type) -> SsaModule {
    let param = ValueId(0);
    let result = ValueId(1);
    let int = Type::Int(IntWidth::I64);
    let function = |id: FuncId, inst, term| SsaFunction {
        id,
        binding_id: BindingId(id.0),
        name: format!("f{}", id.0),
        params: vec![(param, param_ty.clone())],
        param_names: vec!["x".into()],
        ret_ty: int.clone(),
        effects: EffectSet::PURE,
        entry_conv: EntryConvention::TypedNative,
        blocks: vec![BasicBlock {
            id: BlockId(0),
            params: vec![],
            insts: vec![SsaInst {
                result,
                ty: int.clone(),
                op: inst,
                effect: EffectSet::PURE,
                origin: OriginId(0),
            }],
            term,
        }],
        next_value: 2,
        is_exported: false,
        is_closure_fn: false,
        optional_payload_params: vec![],
        vectorizable_loops: vec![],
        vector_idioms: vec![],
    };
    SsaModule {
        name: "relocations".into(),
        descriptors: vec![],
        functions: vec![
            function(
                CALLER,
                InstOp::CallDirect { func: CALLEE, args: vec![param] },
                Terminator::TailCallDirect { func: CALLEE, args: vec![param], origin: OriginId::DUMMY },
            ),
            function(
                CALLEE,
                InstOp::Const(SsaConst::Int(42, IntWidth::I64)),
                Terminator::Return(result),
            ),
        ],
        entry_func: None,
        init_func: None,
    }
}

#[test]
fn x86_omitted_slice_callee_keeps_its_pointer_length_abi() {
    let module = module(Type::ReadSlice(Box::new(Type::Int(IntWidth::I64))));
    for cc in [CallingConv::SysV, CallingConv::Win64] {
        let mut cg = X86_64Codegen::new(cc);
        let full = cg.compile_module(&module);
        let mut subset = cg.compile_subset(&module, &HashSet::from([CALLER])).unwrap();
        assert!(!subset.func_id_offsets.contains_key(&CALLEE));
        let &[(call, CALLEE, Call), (jump, CALLEE, Jump)] = subset.direct_relocations.as_slice() else {
            panic!("expected an unresolved call and an unresolved tail jump");
        };
        let target = full.func_id_offsets[&CALLEE];
        for (field, opcode) in [(call, 0xE8), (jump, 0xE9)] {
            assert_eq!(subset.code[field - 1], opcode);
            assert_eq!(subset.code[field..field + 4], [0; 4]);
            let disp = i32::try_from(target as isize - (field + 4) as isize).unwrap();
            subset.code[field..field + 4].copy_from_slice(&disp.to_le_bytes());
        }
        assert_eq!(subset.code, full.code[..subset.code.len()]);
    }
}

#[test]
fn split_slice_length_survives_register_stack_boundaries_and_widening_tail_calls() {
    let word = Type::Int(IntWidth::USize);
    for preceding in [5, 6, 7, 8, 11, 12, 15] {
        let mut ssa = module(Type::ReadSlice(Box::new(Type::Int(IntWidth::U64))));
        let [caller, callee] = ssa.functions.as_mut_slice() else { unreachable!() };
        let args: Vec<_> = std::iter::repeat_n(ValueId(2), preceding).chain([ValueId(0)]).collect();
        caller.ret_ty = word.clone();
        caller.next_value = 3;
        let body = &mut caller.blocks[0];
        body.insts[0].ty = word.clone();
        body.insts[0].op = InstOp::CallDirect { func: CALLEE, args: args.clone() };
        body.insts.insert(0, SsaInst {
            result: ValueId(2), ty: word.clone(), op: InstOp::Const(SsaConst::UInt(42, IntWidth::USize)),
            effect: EffectSet::PURE, origin: OriginId::DUMMY,
        });
        body.term = Terminator::TailCallDirect { func: CALLEE, args, origin: OriginId::DUMMY };
        callee.ret_ty = word.clone();
        callee.params.splice(..0, (2..2 + preceding as u32).map(|i| (ValueId(i), word.clone())));
        callee.param_names.splice(..0, std::iter::repeat_with(String::new).take(preceding));
        callee.next_value += preceding as u32;
        callee.blocks[0].insts[0].ty = word.clone();
        callee.blocks[0].insts[0].op = InstOp::SliceLen(ValueId(0));
        let jit = JitModule::compile(&ssa).unwrap();
        for len in [0, 1, 19] {
            let data = [91u64; 19];
            assert_eq!(unsafe { jit.call_slice_u64_to_u64("f0", &data[..len]) }, Some(len as u64), "{preceding}");
        }
    }
}

#[test]
fn split_length_does_not_span_a_call_on_the_other_branch() {
    let mut ssa = module(Type::ReadSlice(Box::new(Type::Int(IntWidth::U64))));
    let [caller, callee] = ssa.functions.as_mut_slice() else { unreachable!() };
    let word = Type::Int(IntWidth::USize);
    let inst = |value, ty, op| SsaInst {
        result: ValueId(value), ty, op, effect: EffectSet::PURE, origin: OriginId::DUMMY,
    };
    caller.ret_ty = word.clone();
    caller.next_value = 5;
    caller.blocks = vec![
        BasicBlock {
            id: BlockId(0), params: vec![],
            insts: vec![
                inst(1, word.clone(), InstOp::SliceLen(ValueId(0))),
                inst(2, word.clone(), InstOp::Const(SsaConst::UInt(0, IntWidth::USize))),
                inst(3, Type::Bool, InstOp::Intrinsic {
                    op: flisp_ir::Intrinsic::Ne, args: vec![ValueId(1), ValueId(2)],
                }),
            ],
            term: Terminator::Branch {
                cond: ValueId(3), then_bb: BlockId(1), then_args: vec![],
                else_bb: BlockId(2), else_args: vec![],
            },
        },
        BasicBlock {
            id: BlockId(1), params: vec![], insts: vec![], term: Terminator::Return(ValueId(1)),
        },
        BasicBlock {
            id: BlockId(2), params: vec![],
            insts: vec![inst(4, word.clone(), InstOp::CallDirect { func: CALLEE, args: vec![] })],
            term: Terminator::Return(ValueId(4)),
        },
    ];
    callee.params.clear();
    callee.param_names.clear();
    callee.ret_ty = word.clone();
    callee.blocks[0].insts[0] = inst(1, word, InstOp::Const(SsaConst::UInt(42, IntWidth::USize)));
    let mut arm = Aarch64Codegen::new();
    arm.collect_assembly_listing();
    let asm = arm.compile_module(&ssa).asm_listing;
    assert!(!asm.contains("sub sp, sp"), "unexpected spill or callee save:\n{asm}");
    let jit = JitModule::compile(&ssa).unwrap();
    for (input, expected) in [(&[][..], 42), (&[1, 2, 3][..], 3)] {
        assert_eq!(unsafe { jit.call_slice_u64_to_u64("f0", input) }, Some(expected));
    }
}

#[test]
fn arm_relocation_is_the_branch_word_and_preserves_link_bit() {
    let module = module(Type::Int(IntWidth::I64));
    let mut cg = Aarch64Codegen::new();
    let full = cg.compile_module(&module);
    let mut subset = cg.compile_subset(&module, &HashSet::from([CALLER])).unwrap();
    assert!(!subset.func_id_offsets.contains_key(&CALLEE));
    let &[(call, CALLEE, Call), (jump, CALLEE, Jump)] = subset.direct_relocations.as_slice() else {
        panic!("expected an unresolved BL and an unresolved B");
    };
    let target = full.func_id_offsets[&CALLEE];
    for (offset, opcode) in [(call, 0x9400_0000u32), (jump, 0x1400_0000)] {
        assert_eq!(offset % 4, 0);
        assert_eq!(subset.code[offset..offset + 4], opcode.to_le_bytes());
        let disp = (target as isize - offset as isize) / 4;
        let word = opcode | ((disp as u32) & 0x03FF_FFFF);
        subset.code[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }
    assert_eq!(subset.code, full.code[..target]);
}

#[test]
fn missing_function_signature_is_not_executable_or_linkable() {
    let mut module = module(Type::Int(IntWidth::I64));
    module.functions.pop();
    let error = JitModule::compile(&module).err().expect("JIT accepted a missing callee");
    assert!(error.contains("function 1"), "{error}");
    let selected = HashSet::from([CALLER]);
    let error = X86_64Codegen::new(CallingConv::SysV).compile_subset(&module, &selected).unwrap_err();
    assert!(error.contains("function 1"), "{error}");
    let error = Aarch64Codegen::new().compile_subset(&module, &selected).unwrap_err();
    assert!(error.contains("function 1"), "{error}");
}

fn global_module(ty: Type) -> SsaModule {
    let mut module = module(ty.clone());
    let function = &mut module.functions[0];
    function.ret_ty = ty.clone();
    function.effects = EffectSet::WRITE;
    function.next_value = 3;
    let block = &mut function.blocks[0];
    block.insts = vec![
        SsaInst {
            result: ValueId(1),
            ty: Type::Unit,
            op: InstOp::StoreGlobal(BindingId(42), ValueId(0)),
            effect: EffectSet::WRITE,
            origin: OriginId::DUMMY,
        },
        SsaInst {
            result: ValueId(2),
            ty,
            op: InstOp::LoadGlobal(BindingId(73)),
            effect: EffectSet::PURE,
            origin: OriginId::DUMMY,
        },
    ];
    block.term = Terminator::Return(ValueId(2));
    module
}

#[test]
fn x86_global_relocations_name_disp32_fields() {
    let selected = HashSet::from([CALLER]);
    for cc in [CallingConv::SysV, CallingConv::Win64] {
        let mut cg = X86_64Codegen::new(cc);
        for ty in [Type::Int(IntWidth::I8), Type::Int(IntWidth::USize), Type::Char] {
            let image = cg.compile_subset(&global_module(ty), &selected).unwrap();
            let &[(store, BindingId(42)), (load, BindingId(73))] = image.global_relocations.as_slice() else {
                panic!("expected ordered store and load relocations");
            };
            assert_eq!(&image.code[store - 3..store + 4], &[0x48, 0x89, 0x05, 0, 0, 0, 0]);
            assert_eq!(&image.code[load - 3..load + 4], &[0x48, 0x8b, 0x05, 0, 0, 0, 0]);
        }
    }
}

#[test]
fn arm_global_relocations_name_adrp_and_pair_with_scaled_64_bit_access() {
    let selected = HashSet::from([CALLER]);
    let mut cg = Aarch64Codegen::new();
    for ty in [Type::Int(IntWidth::I8), Type::Int(IntWidth::USize), Type::Char] {
        let image = cg.compile_subset(&global_module(ty), &selected).unwrap();
        let &[(store, BindingId(42)), (load, BindingId(73))] = image.global_relocations.as_slice() else {
            panic!("expected ordered store and load relocations");
        };
        let word = |off| u32::from_le_bytes(image.code[off..off + 4].try_into().unwrap());
        for (off, opcode) in [(store, 0xf900_0100), (load, 0xf940_0100)] {
            assert_eq!(off % 4, 0);
            assert_eq!(word(off), 0x9000_0008);
            assert_eq!(word(off + 4) & !31, opcode);
            assert_ne!(word(off + 4) & 31, 8, "data register aliases page scratch");
        }
    }
}

#[test]
fn unit_globals_need_no_storage_and_non_scalar_globals_are_rejected() {
    let selected = HashSet::from([CALLER]);
    let mut x86 = X86_64Codegen::new(CallingConv::SysV);
    let mut arm = Aarch64Codegen::new();
    let unit = global_module(Type::Unit);
    assert!(x86.compile_subset(&unit, &selected).unwrap().global_relocations.is_empty());
    assert!(arm.compile_subset(&unit, &selected).unwrap().global_relocations.is_empty());
    let nonscalar = global_module(Type::ReadSlice(Box::new(Type::Int(IntWidth::I64))));
    assert!(x86.compile_subset(&nonscalar, &selected).is_err());
    assert!(arm.compile_subset(&nonscalar, &selected).is_err());
}

#[test]
fn relocated_global_access_preserves_scalar_bits() {
    // Use the same opt-in interpreter as the AArch64 scalar tests.
    let Some(python) = std::env::var_os("FLISP_UNICORN_PYTHON") else { return; };
    use std::io::Write;
    use std::process::{Command, Stdio};

    let script = r#"
import struct, sys
from unicorn import Uc, UC_ARCH_ARM64, UC_ARCH_X86, UC_MODE_ARM, UC_MODE_64
from unicorn.arm64_const import UC_ARM64_REG_X0, UC_ARM64_REG_X30, UC_ARM64_REG_SP
from unicorn.x86_const import UC_X86_REG_RAX, UC_X86_REG_RCX, UC_X86_REG_RDI, UC_X86_REG_RSP

base, data, end, stack = 0x18000, 0x13000, 0x18f00, 0x22000
store, load = data + 0x118, data + 0xd88
incoming, loaded = 0xfedcba9876543210, 0x9876543210fedcba
for line in sys.stdin:
    arch, raw, *offsets = line.split()
    arm = arch == 'arm'
    code = bytearray.fromhex(raw)
    for offset, target in zip(map(int, offsets), (store, load)):
        if arm:
            page_delta = ((target >> 12) - ((base + offset) >> 12)) & 0x1fffff
            adrp, access = struct.unpack_from('<II', code, offset)
            adrp |= ((page_delta & 3) << 29) | ((page_delta >> 2) << 5)
            access |= ((target & 0xfff) >> 3) << 10
            struct.pack_into('<II', code, offset, adrp, access)
        else:
            struct.pack_into('<i', code, offset, target - (base + offset + 4))
    uc = Uc(UC_ARCH_ARM64, UC_MODE_ARM) if arm else Uc(UC_ARCH_X86, UC_MODE_64)
    for address in (base, data, stack):
        uc.mem_map(address, 0x1000)
    uc.mem_write(base, bytes(code))
    uc.mem_write(load, struct.pack('<Q', loaded))
    if arm:
        uc.reg_write(UC_ARM64_REG_SP, stack + 0x800)
        uc.reg_write(UC_ARM64_REG_X30, end)
        arg = result = UC_ARM64_REG_X0
    else:
        uc.mem_write(stack + 0x7f8, struct.pack('<Q', end))
        uc.reg_write(UC_X86_REG_RSP, stack + 0x7f8)
        arg = UC_X86_REG_RCX if arch == 'win' else UC_X86_REG_RDI
        result = UC_X86_REG_RAX
    uc.reg_write(arg, incoming)
    uc.emu_start(base, end, count=100)
    assert uc.reg_read(result) == (loaded if offsets else 0), arch
    assert struct.unpack('<Q', uc.mem_read(store, 8))[0] == (incoming if offsets else 0), arch
"#;
    let mut child = Command::new(python).args(["-c", script]).stdin(Stdio::piped()).spawn().unwrap();
    let mut input = std::io::BufWriter::new(child.stdin.take().unwrap());
    let mut write_image = |arch: &str, code: &[u8], relocations: &[(usize, BindingId)]| {
        write!(input, "{arch} ").unwrap();
        for byte in code {
            write!(input, "{byte:02x}").unwrap();
        }
        for (offset, _) in relocations {
            write!(input, " {offset}").unwrap();
        }
        writeln!(input).unwrap();
    };
    let selected = HashSet::from([CALLER]);
    for ty in [Type::Int(IntWidth::USize), Type::Unit] {
        let module = global_module(ty);
        for (arch, cc) in [("sysv", CallingConv::SysV), ("win", CallingConv::Win64)] {
            let image = X86_64Codegen::new(cc).compile_subset(&module, &selected).unwrap();
            write_image(arch, &image.code, &image.global_relocations);
        }
        let image = Aarch64Codegen::new().compile_subset(&module, &selected).unwrap();
        write_image("arm", &image.code, &image.global_relocations);
    }
    input.flush().unwrap();
    drop(input);
    assert!(child.wait().unwrap().success(), "relocated scalar execution failed");
}
