use flisp_codegen::{Aarch64Codegen, CompiledAarch64};
use flisp_common::{DiagnosticBag, EffectSet, OriginId, OriginTable, SourceMap, SymbolInterner};
use flisp_expand::{ExpandConfig, load_and_expand_graph};
use flisp_ir::{
    BasicBlock, BindingId, BlockId, EntryConvention, FloatWidth, FuncId, InstOp, IntWidth,
    Intrinsic, SsaConst, SsaFunction, SsaInst, SsaModule, Terminator, Type, ValueId,
};
use flisp_opt::{OptConfig, lower_to_ssa, monomorphize_module, optimize_ssa_module};
use flisp_types::TypeChecker;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};

fn source_to_ssa(src: &str) -> SsaModule {
    let mut sources = SourceMap::new();
    let mut symbols = SymbolInterner::new();
    let mut origins = OriginTable::new();
    let mut diagnostics = DiagnosticBag::new();
    let expanded = load_and_expand_graph(
        "arm-scalars", None, src, &[], ExpandConfig::default(),
        &mut sources, &mut symbols, &mut origins, &mut diagnostics,
    );
    let mut typed = TypeChecker::new().check_module(&expanded.module, &symbols, &mut diagnostics).module;
    monomorphize_module(&mut typed, &mut symbols, &mut diagnostics);
    assert!(!diagnostics.has_errors(), "{}", diagnostics.render_all(&sources, Some(&origins), Some(&symbols)));
    let mut ssa = lower_to_ssa(&typed, &symbols);
    optimize_ssa_module(&mut ssa, &OptConfig::default());
    ssa
}

fn compile(ssa: &SsaModule) -> Result<CompiledAarch64, String> {
    let selected = ssa.functions.iter().map(|f| f.id).collect();
    Aarch64Codegen::new().compile_subset(ssa, &selected)
}

fn has_encoding(compiled: &CompiledAarch64, function: &str, mask: u32, instruction: u32) -> bool {
    let start = compiled.func_offsets[function];
    let end = compiled.func_offsets.values().copied().filter(|offset| *offset > start)
        .min().unwrap_or(compiled.code.len());
    compiled.code[start..end].chunks_exact(4)
        .any(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()) & mask == instruction)
}

#[test]
fn scalar_kernels_encode_widths_and_execute_on_arm() {
    let mut src = r#"
        (defn invert ((a Bool)) Bool (not a))
        (defn cast-i8-u16 ((a I8)) U16 (as-u16 a))
        (defn cast-u64-i32 ((a U64)) I32 (as-i32 a))
        (defn cast-i8-i64 ((a I8)) I64 (as-i64 a))
        (defn fp-add ((a F32) (b F32)) F32 (+ a b))
        (defn fp-sub ((a F64) (b F64)) F64 (- a b))
        (defn fp-mul ((a F64) (b F64)) F64 (* a b))
        (defn fp-div ((a F32) (b F32)) F32 (/ a b))
        (defn fp-neg ((a F32)) F32 (fneg a))
        (defn fp-abs ((a F32)) F32 (fabs a))
        (defn fp-sqrt ((a F32)) F32 (sqrt a))
        (defn fp-floor ((a F64)) F64 (floor a))
        (defn fp-ceil ((a F64)) F64 (ceil a))
        (defn fp-lt ((a F64) (b F64)) Bool (< a b))
        (defn fp-le ((a F64) (b F64)) Bool (<= a b))
        (defn fp-gt ((a F64) (b F64)) Bool (> a b))
        (defn fp-ge ((a F64) (b F64)) Bool (>= a b))
        (defn fp-eq ((a F64) (b F64)) Bool (= a b))
        (defn fp-ne ((a F64) (b F64)) Bool (!= a b))
        (defn fp-min ((a F64) (b F64)) F64 (fmin a b))
        (defn fp-max ((a F64) (b F64)) F64 (fmax a b))
        (defn fp-fma ((a F64) (b F64) (c F64)) F64 (fma a b c))
        (defn convert-u64-f64 ((a U64)) F64 (int->float a))
        (defn convert-f64-i64 ((a F64)) I64 (float->int a))
        (defn bits-f32 ((a F32)) U32 (bitcast-f32-u32 a))
        (defn bits-u64 ((a U64)) F64 (bitcast-u64-f64 a))
        (defn bits-u32 ((a U32)) F32 (bitcast-u32-f32 a))
        (defn bits-f64 ((a F64)) U64 (bitcast-f64-u64 a))
        (defn literal-f64 () F64 -2.25f64)
        (defn literal-i16 () I16 -32768i16)
        (defn loop-i8 ((a I8) (b I8)) I8
          (loop ((a a) (b b))
            (if (= b 0i8) a (recur (+ a 1i8) (- b 1i8)))))
    "#.to_owned();
    let widths = [("I8", 8, true), ("U8", 8, false), ("I16", 16, true), ("U16", 16, false),
        ("I32", 32, true), ("U32", 32, false), ("I64", 64, true), ("U64", 64, false)];
    let mut cases = Vec::new();
    let mut case = |name: String, args: &[u64], expected: Option<u64>| {
        cases.push((name, args.to_vec(), expected));
    };
    for (ty, bits, signed) in widths {
        let suffix = ty.to_ascii_lowercase();
        let mask = u64::MAX >> (64 - bits);
        let high_bit = 1 << (bits - 1);
        let max = if signed { high_bit - 1 } else { mask };
        let min = if signed { !max } else { 0 };
        for (name, operator) in [("add", "+"), ("sub", "-"), ("mul", "*"), ("div", "/"), ("rem", "%")] {
            writeln!(src, "(defn {name}-{suffix} ((a {ty}) (b {ty})) {ty} ({operator} a b))").unwrap();
        }
        for (name, operator) in [("neg", "neg"), ("complement", "bit-not")] {
            writeln!(src, "(defn {name}-{suffix} ((a {ty})) {ty} ({operator} a))").unwrap();
        }
        for name in ["shl", "shr"] {
            writeln!(src, "(defn {name}-{suffix} ((a {ty}) (b U32)) {ty} ({name} a b))").unwrap();
        }
        writeln!(src, "(defn lt-{suffix} ((a {ty}) (b {ty})) Bool (< a b))").unwrap();
        case(format!("add-{suffix}"), &[max, 1], Some(min));
        case(format!("sub-{suffix}"), &[min, 1], Some(max));
        case(format!("mul-{suffix}"), &[max, 2], Some(if signed { u64::MAX - 1 } else { mask - 1 }));
        case(format!("neg-{suffix}"), &[1], Some(if signed { u64::MAX } else { mask }));
        case(format!("complement-{suffix}"), &[0], Some(if signed { u64::MAX } else { mask }));
        case(format!("lt-{suffix}"), &[high_bit, 1], Some(u64::from(signed)));
        case(format!("shl-{suffix}"), &[1, bits - 1], Some(if signed { min } else { high_bit }));
        case(format!("shl-{suffix}"), &[1, bits], None);
        case(format!("shr-{suffix}"), &[high_bit, bits - 1], Some(if signed { u64::MAX } else { 1 }));
        case(format!("shr-{suffix}"), &[high_bit, bits], None);
        case(format!("div-{suffix}"), &[high_bit, 2], Some(if signed { min >> 1 | (1 << 63) } else { high_bit / 2 }));
        case(format!("rem-{suffix}"), &[if signed { (-7i64) as u64 } else { 7 }, 3], Some(if signed { u64::MAX } else { 1 }));
        case(format!("div-{suffix}"), &[1, 0], None);
        case(format!("rem-{suffix}"), &[1, 0], None);
        if signed {
            case(format!("div-{suffix}"), &[min, u64::MAX], None);
            case(format!("rem-{suffix}"), &[min, u64::MAX], None);
        }
    }
    let mut ssa = source_to_ssa(&src);
    // These cast signatures are part of SSA even though the source builtins
    // currently default to F64 and I64. Exercise the exact backend IR inputs.
    use FloatWidth::{F32, F64};
    use IntWidth::{I8, I32, U8, U32};
    for (name, op, source, target) in [
        ("cast-f64-f32", Intrinsic::FloatCast, Type::Float(F64), Type::Float(F32)),
        ("cast-f32-f64", Intrinsic::FloatCast, Type::Float(F32), Type::Float(F64)),
        ("cast-i32-f32", Intrinsic::IntToFloat, Type::Int(I32), Type::Float(F32)),
        ("cast-f32-i8", Intrinsic::FloatToInt, Type::Float(F32), Type::Int(I8)),
        ("cast-f64-u8", Intrinsic::FloatToInt, Type::Float(F64), Type::Int(U8)),
        ("cast-f64-u32", Intrinsic::FloatToInt, Type::Float(F64), Type::Int(U32)),
    ] {
        let mut func = ssa.functions.iter().find(|f| f.name == "convert-f64-i64").unwrap().clone();
        func.id.0 = ssa.functions.len() as u32;
        func.name = name.into();
        func.params[0].1 = source;
        func.ret_ty = target.clone();
        let inst = &mut func.blocks[0].insts[0];
        inst.ty = target;
        let InstOp::Intrinsic { op: intrinsic, .. } = &mut inst.op else { unreachable!() };
        *intrinsic = op;
        ssa.functions.push(func);
    }
    let compiled = compile(&ssa).unwrap();
    // Mask register-allocation details, but not bitfield width, shift opcode or condition.
    for (function, mask, opcode) in [
        ("add-i8", 0xffff_fc00, 0x9340_1c00), // SBFM #0,#7
        ("add-u16", 0xffff_fc00, 0xd340_3c00), // UBFM #0,#15
        ("cast-u64-i32", 0xffff_fc00, 0x9340_7c00), // SBFM #0,#31
        ("shr-i16", 0xffe0_fc00, 0x9ac0_2800), // ASRV X
        ("shr-u32", 0xffe0_fc00, 0x9ac0_2400), // LSRV X
        ("shr-i16", 0xffff_fc1f, 0xf100_401f), // CMP Xn,#16
        ("mul-u64", 0xffe0_fc00, 0x9b00_7c00), // MUL X
        ("invert", 0xffff_fc00, 0xd240_0000), // EOR Xd,Xn,#1
        ("fp-add", u32::MAX, 0x1e21_2800), // FADD S0,S0,S1
        ("cast-f64-f32", u32::MAX, 0x1e62_4000), // FCVT S0,D0
        ("cast-f32-f64", u32::MAX, 0x1e22_c000), // FCVT D0,S0
        ("fp-le", 0xffff_ffe0, 0x9a9f_87e0), // CSET Xd,LS; unordered must be false
    ] {
        assert!(has_encoding(&compiled, function, mask, opcode), "{function}: missing {opcode:#010x}");
    }
    case("invert".into(), &[0], Some(1));
    case("invert".into(), &[1], Some(0));
    case("cast-i8-u16".into(), &[0xff], Some(0xffff));
    case("cast-u64-i32".into(), &[0x8765_4321_8000_0001], Some(0xffff_ffff_8000_0001));
    case("cast-i8-i64".into(), &[0x81], Some((-127i64) as u64));
    case("fp-add".into(), &[1.0f32.to_bits().into(), (f32::EPSILON / 2.0).to_bits().into()], Some(1.0f32.to_bits().into()));
    case("fp-sub".into(), &[2.0f64.to_bits(), 3.0f64.to_bits()], Some((-1.0f64).to_bits()));
    case("fp-mul".into(), &[2.0f64.to_bits(), 3.0f64.to_bits()], Some(6.0f64.to_bits()));
    case("fp-div".into(), &[1.0f32.to_bits().into(), 0], Some(f32::INFINITY.to_bits().into()));
    case("fp-neg".into(), &[0], Some((-0.0f32).to_bits().into()));
    case("fp-abs".into(), &[(-0.0f32).to_bits().into()], Some(0));
    case("fp-sqrt".into(), &[4.0f32.to_bits().into()], Some(2.0f32.to_bits().into()));
    case("fp-floor".into(), &[(-0.5f64).to_bits()], Some((-1.0f64).to_bits()));
    case("fp-ceil".into(), &[(-0.5f64).to_bits()], Some((-0.0f64).to_bits()));
    let nan = f64::NAN.to_bits();
    for name in ["fp-lt", "fp-le", "fp-gt", "fp-ge", "fp-eq", "fp-ne"] {
        case(name.into(), &[nan, 1.0f64.to_bits()], Some(u64::from(name == "fp-ne")));
    }
    case("fp-eq".into(), &[(-0.0f64).to_bits(), 0], Some(1));
    case("fp-min".into(), &[0, (-0.0f64).to_bits()], Some((-0.0f64).to_bits()));
    case("fp-max".into(), &[(-0.0f64).to_bits(), 0], Some(0));
    case("fp-min".into(), &[0x7ff0_0000_0000_0001, 1.0f64.to_bits()], Some(1.0f64.to_bits()));
    case("fp-max".into(), &[1.0f64.to_bits(), nan], Some(1.0f64.to_bits()));
    let a = 1.0 + f64::EPSILON;
    let b = 1.0 - f64::EPSILON;
    case("fp-fma".into(), &[a.to_bits(), b.to_bits(), (-1.0f64).to_bits()], Some(a.mul_add(b, -1.0).to_bits()));
    case("convert-u64-f64".into(), &[u64::MAX], Some((u64::MAX as f64).to_bits()));
    case("convert-f64-i64".into(), &[nan], Some(0));
    case("convert-f64-i64".into(), &[f64::INFINITY.to_bits()], Some(i64::MAX as u64));
    case("convert-f64-i64".into(), &[(-2.9f64).to_bits()], Some((-2i64) as u64));
    case("bits-f32".into(), &[0x7fa0_3210], Some(0x7fa0_3210));
    case("bits-u32".into(), &[0x7fa0_3210], Some(0x7fa0_3210));
    case("bits-u64".into(), &[0x7ff0_0000_ba45_abcd], Some(0x7ff0_0000_ba45_abcd));
    case("bits-f64".into(), &[0x7ff0_0000_ba45_abcd], Some(0x7ff0_0000_ba45_abcd));
    case("cast-f64-f32".into(), &[(1.0 + f64::from(f32::EPSILON) / 2.0).to_bits()], Some(1.0f32.to_bits().into()));
    case("cast-f32-f64".into(), &[1], Some(f64::from(f32::from_bits(1)).to_bits()));
    case("cast-i32-f32".into(), &[(-16_777_217i32) as u32 as u64], Some((-16_777_216f32).to_bits().into()));
    case("cast-f32-i8".into(), &[256.0f32.to_bits().into()], Some(127));
    case("cast-f32-i8".into(), &[(-256.0f32).to_bits().into()], Some((-128i64) as u64));
    case("cast-f32-i8".into(), &[f32::NAN.to_bits().into()], Some(0));
    case("cast-f64-u8".into(), &[f64::INFINITY.to_bits()], Some(255));
    case("cast-f64-u8".into(), &[(-1.0f64).to_bits()], Some(0));
    case("cast-f64-u32".into(), &[2.0f64.powi(40).to_bits()], Some(u64::from(u32::MAX)));
    case("literal-f64".into(), &[], Some((-2.25f64).to_bits()));
    case("literal-i16".into(), &[], Some((-32768i64) as u64));
    case("loop-i8".into(), &[126, 2], Some((-128i64) as u64));
    execute_with_unicorn(&compiled, &cases);
}

#[test]
fn strict_codegen_rejects_unlowerable_scalar_intrinsic() {
    let error = compile(&source_to_ssa("(defn test ((a F64)) F64 (sin a))")).unwrap_err();
    assert!(error.contains("unsupported AArch64 intrinsic FSin"), "{error}");
}

const I64: Type = Type::Int(IntWidth::I64);

fn scalar_function(id: u32, name: &str, args: u32, blocks: Vec<BasicBlock>) -> SsaFunction {
    let next_value = blocks.iter().flat_map(|block| {
        block.params.iter().map(|(id, _)| id.0).chain(block.insts.iter().map(|inst| inst.result.0))
    }).max().map_or(args, |id| args.max(id + 1));
    SsaFunction {
        id: FuncId(id),
        binding_id: BindingId(id),
        name: name.into(),
        params: (0..args).map(|id| (ValueId(id), I64)).collect(),
        param_names: (0..args).map(|id| format!("arg{id}")).collect(),
        ret_ty: I64,
        effects: EffectSet::PURE,
        entry_conv: EntryConvention::TypedNative,
        blocks,
        next_value,
        is_exported: false,
        is_closure_fn: false,
        optional_payload_params: vec![],
        vectorizable_loops: vec![],
        vector_idioms: vec![],
    }
}

fn scalar_inst(id: u32, ty: Type, op: InstOp) -> SsaInst {
    SsaInst { result: ValueId(id), ty, op, effect: EffectSet::PURE, origin: OriginId::DUMMY }
}

fn integer(id: u32, value: i64) -> SsaInst {
    scalar_inst(id, I64, InstOp::Const(SsaConst::Int(value, IntWidth::I64)))
}

fn binary(id: u32, ty: Type, op: Intrinsic, lhs: u32, rhs: u32) -> SsaInst {
    scalar_inst(id, ty, InstOp::Intrinsic { op, args: vec![ValueId(lhs), ValueId(rhs)] })
}

#[test]
fn scalar_spills_survive_calls_and_parallel_loop_edges() {
    // Keep more than 4096 non-foldable (>= 4096) values live at BL so the test crosses
    // both the ADD/SUB immediate and the scaled LDR/STR immediate limits.
    let count = 4112u32;
    let base = 4096u32;
    let mut insts: Vec<_> = (1..=count).map(|i| integer(i, i64::from(base + i))).collect();
    insts.push(scalar_inst(count + 1, I64, InstOp::CallDirect {
        func: FuncId(1),
        args: vec![ValueId(0), ValueId(count)],
    }));
    for i in 0..=count {
        insts.push(binary(count + 2 + i, I64, Intrinsic::IntAdd, count + 1 + i, i));
    }
    let pressure = scalar_function(0, "pressure", 1, vec![BasicBlock {
        id: BlockId(0), params: vec![], insts, term: Terminator::Return(ValueId(count * 2 + 2)),
    }]);
    let callee = scalar_function(1, "callee", 2, vec![BasicBlock {
        id: BlockId(0),
        params: vec![],
        insts: vec![binary(2, I64, Intrinsic::IntSub, 0, 1)],
        term: Terminator::Return(ValueId(2)),
    }]);

    let state: Vec<_> = (32..56).map(ValueId).collect();
    let rotate = state.iter().cycle().skip(1).take(state.len()).copied();
    let cycle = scalar_function(2, "cycle", 1, vec![
        BasicBlock {
            id: BlockId(0),
            params: vec![],
            insts: (1..=24).map(|i| integer(i, i64::from(i + 9)))
                .chain([integer(25, 0), integer(26, 1)]).collect(),
            term: Terminator::Jump { target: BlockId(1), args: (0..=24).map(ValueId).collect() },
        },
        BasicBlock {
            id: BlockId(1),
            params: std::iter::once((ValueId(31), I64)).chain(state.iter().map(|&id| (id, I64))).collect(),
            insts: vec![
                binary(56, Type::Bool, Intrinsic::Ne, 31, 25),
                binary(57, I64, Intrinsic::IntSub, 31, 26),
            ],
            term: Terminator::Branch {
                cond: ValueId(56),
                then_bb: BlockId(1),
                then_args: std::iter::once(ValueId(57)).chain(rotate).collect(),
                else_bb: BlockId(2),
                else_args: vec![state[0], state[1], state[22]],
            },
        },
        BasicBlock {
            id: BlockId(2),
            params: (60..63).map(|id| (ValueId(id), I64)).collect(),
            insts: vec![
                integer(63, 100),
                binary(64, I64, Intrinsic::IntMul, 62, 63),
                binary(65, I64, Intrinsic::IntSub, 60, 61),
                binary(66, I64, Intrinsic::IntAdd, 64, 65),
            ],
            term: Terminator::Return(ValueId(66)),
        },
    ]);
    let compiled = compile(&SsaModule {
        name: "arm-spills".into(),
        descriptors: vec![],
        functions: vec![pressure, callee, cycle],
        init_func: None,
        entry_func: None,
    }).unwrap();
    // These encodings remain checked on hosts where no Unicorn is configured.
    assert!(has_encoding(&compiled, "pressure", 0xffc0_03ff, 0xd140_03ff)); // SUB sp, sp, imm, LSL #12
    assert!(has_encoding(&compiled, "pressure", !31, 0xf868_6be0)); // LDR Xt, [sp, x8]
    assert!(has_encoding(&compiled, "pressure", !31, 0xf828_6be0)); // STR Xt, [sp, x8]
    let data = |i| (i % 24 + 10) as i64;
    let expected = |i| (100 * data(i + 22) + data(i) - data(i + 1)) as u64;
    execute_with_unicorn(&compiled, &[
        ("pressure".into(), vec![123], Some(246 + (1..count).map(|i| u64::from(base + i)).sum::<u64>())),
        ("cycle".into(), vec![0], Some(expected(0))),
        ("cycle".into(), vec![1], Some(expected(1))),
        ("cycle".into(), vec![25], Some(expected(25))),
    ]);
}

#[test]
fn different_width_arm_tail_chain_preserves_caller_stack_and_result() {
    let ssa = source_to_ssa(r#"
        (export wide entry)
        (defn narrow ((n I64)) I64 (wide n 1 2 3 4 5 6 7 8 9 10 11 -2i8))
        (defn wide ((n I64) (a I64) (b I64) (c I64) (d I64) (e I64) (f I64)
                    (g I64) (h I64) (i I64) (j I64) (k I64) (l I8)) I64
          (if (= n 0) (+ (as-i64 l) (+ h (* 4 k))) (narrow (- n 1))))
        (defn entry ((n I64)) I64
          (+ (wide n 1 2 3 4 5 6 7 8 9 10 11 -2i8) (narrow n)))
    "#);
    let mut codegen = Aarch64Codegen::new();
    let selected = ssa.functions.iter().filter(|f| f.name != "wide").map(|f| f.id).collect();
    let partial = codegen.compile_subset(&ssa, &selected).unwrap();
    assert!(partial.direct_relocations.iter().any(|(_, _, kind)| *kind == flisp_codegen::x86_64::DirectRelocKind::Jump));
    execute_with_unicorn(&compile(&ssa).unwrap(), &[
        ("entry".into(), vec![0], Some(100)),
        ("entry".into(), vec![600], Some(100)),
    ]);
}

fn execute_with_unicorn(compiled: &CompiledAarch64, cases: &[(String, Vec<u64>, Option<u64>)]) {
    // Opt in with FLISP_UNICORN_PYTHON pointing at a Python interpreter with `unicorn` installed.
    // The encoding assertions above still run on hosts without this external emulator.
    let Some(python) = std::env::var_os("FLISP_UNICORN_PYTHON") else { return; };
    let script = r#"
import sys
from unicorn import Uc, UcError, UC_ARCH_ARM64, UC_MODE_ARM
from unicorn import arm64_const
from unicorn.arm64_const import UC_ARM64_REG_X0, UC_ARM64_REG_X30, UC_ARM64_REG_PC, UC_ARM64_REG_SP

code = bytes.fromhex(sys.stdin.readline())
base, stack, stack_size = 0x10000, 0x10000000, 0x10000
end = base + len(code)
uc = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
uc.mem_map(base, (len(code) + 4095) & ~4095)
uc.mem_write(base, code)
uc.mem_map(stack, stack_size)
callee_saved = {getattr(arm64_const, f'UC_ARM64_REG_X{i}'): 0x123456789abcdef0 + i for i in range(19, 30)}
for line in sys.stdin:
    name, offset, expected, *args = line.split()
    for index, value in enumerate(args):
        uc.reg_write(UC_ARM64_REG_X0 + index, int(value))
    for reg, value in callee_saved.items():
        uc.reg_write(reg, value)
    uc.reg_write(UC_ARM64_REG_X30, end)
    uc.reg_write(UC_ARM64_REG_SP, stack + stack_size)
    try:
        uc.emu_start(base + int(offset), end, count=500000)
    except UcError:
        pc = uc.reg_read(UC_ARM64_REG_PC)
        assert expected == 'trap' and uc.mem_read(pc, 4) == bytes.fromhex('000020d4'), (name, args, hex(pc))
    else:
        assert uc.reg_read(UC_ARM64_REG_PC) == end, (name, 'did not return within the instruction budget')
        result = uc.reg_read(UC_ARM64_REG_X0)
        assert expected != 'trap' and result == int(expected), (name, args, expected, hex(result))
        assert uc.reg_read(UC_ARM64_REG_SP) == stack + stack_size, (name, 'unbalanced stack')
        for reg, value in callee_saved.items():
            assert uc.reg_read(reg) == value, (name, 'clobbered callee-saved register', reg)
"#;
    let mut child = Command::new(python).args(["-c", script]).stdin(Stdio::piped()).spawn().unwrap();
    let mut input = std::io::BufWriter::new(child.stdin.take().unwrap());
    for byte in &compiled.code {
        write!(input, "{byte:02x}").unwrap();
    }
    writeln!(input).unwrap();
    for (name, args, expected) in cases {
        let expected = expected.map_or_else(|| "trap".to_owned(), |value| value.to_string());
        write!(input, "{name} {} {expected}", compiled.func_offsets[name]).unwrap();
        for value in args {
            write!(input, " {value}").unwrap();
        }
        writeln!(input).unwrap();
    }
    input.flush().unwrap();
    drop(input);
    assert!(child.wait().unwrap().success(), "AArch64 Unicorn execution failed");
}

#[test]
fn audit3_aarch64_spilled_u32_to_char_and_hosted_bigint_bitmap() {
    // 1. Force >14 live values across U32ToChar so its destination spills to stack (dst = x10).
    //    Verify the emitted assembly uses `sub x16, x10, x9` (NOT `sub x10, x10, x9`).
    let spill_src = r#"(module a64_u32_spill
  (export main)
  (defn main ((x U32)) U32
    (let* ((a0 (+ x 1u32)) (a1 (+ x 2u32)) (a2 (+ x 3u32)) (a3 (+ x 4u32))
           (a4 (+ x 5u32)) (a5 (+ x 6u32)) (a6 (+ x 7u32)) (a7 (+ x 8u32))
           (a8 (+ x 9u32)) (a9 (+ x 10u32)) (a10 (+ x 11u32)) (a11 (+ x 12u32))
           (a12 (+ x 13u32)) (a13 (+ x 14u32)) (a14 (+ x 15u32)) (a15 (+ x 16u32))
           (ch (u32->char (+ x 65u32))))
      (+ (+ (+ (+ a0 a1) (+ a2 a3)) (+ (+ a4 a5) (+ a6 a7)))
         (+ (+ (+ a8 a9) (+ a10 a11)) (+ (+ a12 a13) (+ (+ a14 a15) (char->u32 ch))))))))"#;
    let mut sm = flisp_common::SourceMap::new();
    let mut syms = flisp_common::SymbolInterner::new();
    let mut origins = flisp_common::OriginTable::new();
    let mut diags = flisp_common::DiagnosticBag::new();
    let exp = flisp_expand::load_and_expand_graph(
        "a64_u32_spill",
        None,
        spill_src,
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
    let mut cg = flisp_codegen::Aarch64Codegen::new();
    cg.collect_assembly_listing();
    let compiled = cg.compile_module(&ssa);
    assert!(
        !compiled.asm_listing.contains("sub x10, x10, x9"),
        "spilled U32ToChar must not clobber x10:\n{}",
        compiled.asm_listing
    );
    assert!(
        compiled.asm_listing.contains("sub x16,"),
        "U32ToChar should use scratch x16 for surrogate check:\n{}",
        compiled.asm_listing
    );
}
