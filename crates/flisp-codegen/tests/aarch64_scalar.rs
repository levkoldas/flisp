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
fn constant_shifts_fold_only_counts_inside_the_operand_width() {
    let mut ssa = source_to_ssa(r#"
        (defn high ((x U64)) U64 (/ x 9223372036854775808u64))
        (defn narrow ((x I8)) I8 (shl x 1u32))
        (defn signed-right ((x I8)) I8 (shr x 3u32))
        (defn invalid ((x U8)) U8 (shr x 8u32))
        (defn dynamic ((x U8) (n U32)) U8 (shl x n))
    "#);
    for f in &mut ssa.functions {
        for inst in f.blocks.iter_mut().flat_map(|b| &mut b.insts) {
            if matches!(inst.op, InstOp::Intrinsic { op: Intrinsic::Shr | Intrinsic::Shl, .. }) {
                inst.effect = EffectSet::PURE;
            }
        }
    }
    let arm = compile(&ssa).unwrap();
    assert!(has_encoding(&arm, "high", 0xffff_fc00, 0xd37f_fc00));
    assert!(has_encoding(&arm, "narrow", 0xffff_fc00, 0x937f_1800));
    assert!(has_encoding(&arm, "signed-right", 0xffff_fc00, 0x9343_1c00));
    for name in ["invalid", "dynamic"] {
        assert!(has_encoding(&arm, name, 0xffff_fc1f, 0xf100_201f));
    }
    execute_with_unicorn(&arm, &[
        ("high".into(), vec![u64::MAX], Some(1)),
        ("narrow".into(), vec![127], Some((-2i64) as u64)),
        ("signed-right".into(), vec![(-127i64) as u64], Some((-16i64) as u64)),
        ("invalid".into(), vec![1], None),
        ("dynamic".into(), vec![1, 256], None),
    ]);
}

#[test]
fn scalar_selects_consume_integer_and_float_flags() {
    let mut source = r#"
        (defn distance ((x I64) (y I64)) I64 (if (> x y) (- x y) (- y x)))
        (defn narrow ((x I8)) I8 (if (< x -3i8) x 0i8))
        (defn cap ((x U64)) U64 (if (< 8192u64 x) 0u64 x))
        (defn clip ((x F32)) F32 (if (<= 0.0f32 x) x 0.0f32))
    "#.to_owned();
    let relations = [
        ("lt", "<", 4u32, (|x: f64, y: f64| x < y) as fn(f64, f64) -> bool),
        ("le", "<=", 9, |x, y| x <= y),
        ("gt", ">", 12, |x, y| x > y),
        ("ge", ">=", 10, |x, y| x >= y),
        ("eq", "=", 0, |x, y| x == y),
        ("ne", "!=", 1, |x, y| x != y),
    ];
    for (name, op, _, _) in relations {
        writeln!(source, "(defn {name} ((x F64) (y F64)) F64 (if ({op} x y) x y))").unwrap();
    }
    let arm = compile(&source_to_ssa(&source)).unwrap();
    let fused = |name: &str, mask, opcode| {
        assert!(has_encoding(&arm, name, mask, opcode), "{name}: missing {opcode:#010x}");
        assert!(!has_encoding(&arm, name, 0xffff_0fe0, 0x9a9f_07e0), "{name}: redundant cset");
    };
    fused("distance", 0xffe0_fc00, 0x9a80_c000);
    fused("narrow", 0xffff_fc1f, 0xb100_0c1f);
    fused("narrow", 0xffff_fc00, 0x9a9f_b000);
    fused("cap", 0xffff_fc1f, 0xf140_081f);
    fused("cap", 0xffe0_ffe0, 0x9a80_83e0);
    fused("clip", u32::MAX, 0x1e20_2008);
    fused("clip", 0xffff_fc00, 0x9a9f_a000);
    for name in ["narrow", "cap", "clip"] {
        assert!(!has_encoding(&arm, name, 0xff80_0000, 0xd280_0000), "{name}: materialized literal");
    }
    let mut cases = vec![
        ("distance".into(), vec![12, 4], Some(8)),
        ("distance".into(), vec![u64::MAX, 12], Some(13)),
        ("narrow".into(), vec![0x80], Some((-128i64) as u64)),
        ("narrow".into(), vec![0xfd], Some(0)),
        ("cap".into(), vec![8192], Some(8192)),
        ("cap".into(), vec![u64::MAX], Some(0)),
    ];
    for x in [f32::NAN, -3.0, -0.0, 2.0] {
        let bits = u64::from(x.to_bits());
        cases.push(("clip".into(), vec![bits], Some(if x >= 0.0 { bits } else { 0 })));
    }
    for (name, _, code, predicate) in relations {
        fused(name, u32::MAX, 0x1e61_2000);
        fused(name, 0xffe0_fc00, 0x9a80_0000 | (code << 12));
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        for (x, y) in [(nan, 3.0), (4.0, nan), (-0.0, 0.0), (-3.0, 7.0), (2.0, -5.0)] {
            let result = if predicate(x, y) { x } else { y };
            cases.push((name.into(), vec![x.to_bits(), y.to_bits()], Some(result.to_bits())));
        }
    }
    execute_with_unicorn(&arm, &cases);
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
fn native_reductions_respect_width_seed_rounding_and_unaligned_slice_ends() {
    let mut source = String::new();
    let widths = [("I8", 1), ("U8", 1), ("I16", 2), ("U16", 2), ("I32", 4), ("U32", 4),
                  ("I64", 8), ("U64", 8), ("ISize", 8), ("USize", 8), ("F32", 4), ("F64", 8)];
    for (ty, _) in widths {
        for mode in ["ordered", "fast"] {
            writeln!(source, "(defn {mode}-{ty} ((a (ReadSlice {ty})) (x {ty})) {ty} (reduce-{mode} a x))").unwrap();
        }
    }
    let ssa = source_to_ssa(&source);
    let arm = Aarch64Codegen::new().compile_module(&ssa);
    let jit = flisp_codegen::JitModule::compile(&ssa).unwrap();
    let mut cases = Vec::new();
    for (ty, bytes) in widths {
        for mode in ["fast", "ordered"] {
            let name = format!("{mode}-{ty}");
            let call: unsafe extern "C" fn(*const u8, usize, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_ptr(&name).unwrap()) };
            let mut check = |data: &[u8], seed, expected| {
                let len = data.len() / bytes;
                let mut unaligned = vec![0x5a];
                unaligned.extend_from_slice(data);
                let actual = unsafe { call(unaligned[1..].as_ptr(), len, seed) };
                assert_eq!(actual, expected, "{name} len={len}");
                cases.push((name.clone(), data.to_vec(), seed, expected, len));
            };
            let mut data = Vec::new();
            let seed = match ty { "F32" => u64::from(1.25f32.to_bits()), "F64" => 1.25f64.to_bits(), _ => 109 };
            let mut acc = seed;
            let mut float = 1.25;
            for i in 0..=265u64 {
                let shift = 64 - bytes * 8;
                let expected = match ty {
                    "F32" => u64::from((float as f32).to_bits()),
                    "F64" => (float as f64).to_bits(),
                    _ if ty.starts_with('I') => (((acc << shift) as i64) >> shift) as u64,
                    _ => (acc << shift) >> shift,
                };
                if i <= 35 || matches!(i, 63..=65 | 127..=129 | 255..=257 | 265) { check(&data, seed, expected); }
                let x = (i % 17) as f64 - 7.5;
                float += x;
                let val = match ty {
                    "F32" => u64::from((x as f32).to_bits()), "F64" => x.to_bits(),
                    _ => i.wrapping_mul(0x9e37_79b9_7f4a_7c15),
                };
                acc = acc.wrapping_add(val);
                data.extend_from_slice(&val.to_le_bytes()[..bytes]);
            }
            if ty.starts_with('F') {
                let negative_zero = 1u64 << (bytes * 8 - 1);
                check(&[], negative_zero, negative_zero);
                check(&negative_zero.to_le_bytes()[..bytes].repeat(97), negative_zero, negative_zero);
                if mode == "ordered" {
                    let huge = if bytes == 4 { u64::from(1e30f32.to_bits()) } else { 1e30f64.to_bits() };
                    let mut values = (huge | negative_zero).to_le_bytes()[..bytes].to_vec();
                    values.extend_from_slice(&seed.to_le_bytes()[..bytes].repeat(64));
                    check(&values, huge, if bytes == 4 { u64::from(80f32.to_bits()) } else { 80f64.to_bits() });
                }
                let nan = if bytes == 4 { u64::from(f32::NAN.to_bits()) } else { f64::NAN.to_bits() };
                check(&nan.to_le_bytes()[..bytes], seed, nan);
            }
        }
    }
    run_unicorn(&arm, |run| {
        for (name, data, seed, expected, len) in cases {
            run(&name, &[DATA_END - data.len() as u64, len as u64, seed], Some(expected), &data, &data);
        }
    });
}

#[test]
fn scalar_slice_recurrence_keeps_both_words_off_the_stack() {
    use flisp_codegen::{CallingConv, JitModule, X86_64Codegen};

    let ssa = source_to_ssa(r#"
        (defn alternating ((xs (ReadSlice U64))) U64
          (loop ((i 0) (acc 7u64))
            (if (< i (length xs))
                (recur (+ i 1) (- (ref xs i) acc))
                acc)))
    "#);
    for cc in [CallingConv::SysV, CallingConv::Win64] {
        let mut cg = X86_64Codegen::new(cc);
        cg.collect_assembly_listing();
        let asm = cg.compile_module(&ssa).asm_listing;
        assert!(!asm.contains("push rbp") && !asm.contains("sub rsp"), "{cc:?}: {asm}");
    }
    let mut arm = Aarch64Codegen::new();
    arm.collect_assembly_listing();
    let asm = arm.compile_module(&ssa).asm_listing;
    assert!(!asm.contains("sub sp, sp"), "{asm}");
    let jit = JitModule::compile(&ssa).unwrap();
    let values = [2u64, 19, u64::MAX, 3, 0, 47, 98];
    for len in 0..=values.len() {
        let input = &values[..len];
        let expected = input.iter().fold(7u64, |a, x| x.wrapping_sub(a));
        assert_eq!(unsafe { jit.call_slice_u64_to_u64("alternating", input) }, Some(expected));
    }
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
fn select_fusion_preserves_shared_conditions_effects_and_spills() {
    let select = |id, cond, yes, no| scalar_inst(id, I64, InstOp::Select {
        cond: ValueId(cond), then_val: ValueId(yes), else_val: ValueId(no),
    });
    let shared = scalar_function(0, "shared", 2, vec![BasicBlock {
        id: BlockId(0), params: vec![], insts: vec![
            binary(2, Type::Bool, Intrinsic::Lt, 0, 1),
            select(3, 2, 0, 1), select(4, 2, 1, 0),
            binary(5, I64, Intrinsic::IntSub, 4, 3),
        ], term: Terminator::Return(ValueId(5)),
    }]);
    let mut div = binary(3, I64, Intrinsic::IntDiv, 0, 1);
    div.effect = EffectSet::RAISE;
    let mut trapping = scalar_function(1, "trapping", 2, vec![BasicBlock {
        id: BlockId(0), params: vec![], insts: vec![
            binary(2, Type::Bool, Intrinsic::Gt, 0, 1), div, select(4, 2, 0, 3),
        ], term: Terminator::Return(ValueId(4)),
    }]);
    trapping.effects = EffectSet::RAISE;
    let zero = scalar_function(2, "zero", 1, vec![BasicBlock {
        id: BlockId(0), params: vec![], insts: vec![
            integer(1, 0), binary(2, Type::Bool, Intrinsic::Ge, 0, 1), select(3, 2, 0, 1),
        ], term: Terminator::Return(ValueId(3)),
    }]);
    let mut combine = Vec::new();
    for i in 0..66 {
        combine.push(binary(97 + i, I64, Intrinsic::IntAdd, 96 + i, 30 + i));
    }
    let pressure = scalar_function(3, "pressure", 26, vec![
        BasicBlock {
            id: BlockId(0), params: vec![], insts: vec![
                binary(26, Type::Bool, Intrinsic::Le, 22, 23), select(27, 26, 24, 25),
            ], term: Terminator::Jump {
                target: BlockId(1), args: (0..22).cycle().take(66).chain([27]).map(ValueId).collect(),
            },
        },
        BasicBlock {
            id: BlockId(1), params: (30..=96).map(|v| (ValueId(v), I64)).collect(),
            insts: combine, term: Terminator::Return(ValueId(162)),
        },
    ]);
    let arm = compile(&SsaModule {
        name: "select-guards".into(), functions: vec![shared, trapping, zero, pressure],
        descriptors: vec![], init_func: None, entry_func: None,
    }).unwrap();
    for name in ["shared", "trapping"] {
        assert!(has_encoding(&arm, name, 0xffff_0fe0, 0x9a9f_07e0), "{name}: missing cset");
    }
    assert!(!has_encoding(&arm, "zero", 0xff80_0000, 0xd280_0000));
    assert!(has_encoding(&arm, "zero", 0xffff_fc00, 0x9a9f_a000));
    assert!(has_encoding(&arm, "pressure", 0xffe0_fc00, 0x9a80_d000));
    assert!(!has_encoding(&arm, "pressure", 0xffff_0fe0, 0x9a9f_07e0));
    let mut cases = vec![
        ("shared".into(), vec![4, 9], Some(5)), ("shared".into(), vec![11, 2], Some(9)),
        ("trapping".into(), vec![5, 0], None), ("trapping".into(), vec![5, 2], Some(5)),
        ("trapping".into(), vec![4, 4], Some(1)),
        ("zero".into(), vec![9], Some(9)), ("zero".into(), vec![u64::MAX], Some(0)),
    ];
    for (a, b, expected) in [(u64::MAX, 2, 123), (7, 3, 84)] {
        let args = (1..=22).chain([a, b, 123, 84]).collect();
        cases.push(("pressure".into(), args, Some(3 * (1..=22).sum::<u64>() + expected)));
    }
    execute_with_unicorn(&arm, &cases);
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
    run_unicorn(compiled, |run| {
        for (name, args, expected) in cases {
            run(name, args, *expected, &[], &[]);
        }
    });
}

const CODE_BASE: usize = 0x10000;
const DATA_END: u64 = 0x2000_1000;

type ArmCase<'a> = dyn FnMut(&str, &[u64], Option<u64>, &[u8], &[u8]) + 'a;

fn run_unicorn(compiled: &CompiledAarch64, cases: impl FnOnce(&mut ArmCase<'_>)) {
    // Opt in with FLISP_UNICORN_PYTHON pointing at a Python interpreter with `unicorn` installed.
    // The encoding assertions above still run on hosts without this external emulator.
    let Some(python) = std::env::var_os("FLISP_UNICORN_PYTHON") else { return; };
    let script = r#"
import sys
from unicorn import Uc, UcError, UC_ARCH_ARM64, UC_MODE_ARM
from unicorn import arm64_const
from unicorn.arm64_const import UC_ARM64_REG_X0, UC_ARM64_REG_X30, UC_ARM64_REG_PC, UC_ARM64_REG_SP

code = bytes.fromhex(sys.stdin.readline())
base, stack, stack_size = int(sys.argv[2]), 0x10000000, 0x10000
end = base + len(code)
uc = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
uc.mem_map(base, (len(code) + 4095) & ~4095)
uc.mem_write(base, code)
uc.mem_map(stack, stack_size)
callee_saved = {getattr(arm64_const, f'UC_ARM64_REG_X{i}'): 0x123456789abcdef0 + i for i in range(18, 30)}
callee_saved.update({getattr(arm64_const, f'UC_ARM64_REG_D{i}'): 0xfedcba9876543210 + i for i in range(8, 16)})
arg_regs = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]
data_end = int(sys.argv[1])
uc.mem_map(data_end - 4096, 4096)
for line in sys.stdin:
    case, before, after = line.split('|')
    name, offset, expected, *args = case.split()
    data = bytes.fromhex(before)
    if data:
        uc.mem_write(data_end - len(data), data)
    sp = stack + stack_size - ((max(0, len(args) - len(arg_regs)) + 1) // 2) * 16
    for index, value in enumerate(args):
        if index < len(arg_regs):
            uc.reg_write(UC_ARM64_REG_X0 + arg_regs[index], int(value))
        else:
            uc.mem_write(sp + (index - len(arg_regs)) * 8, int(value).to_bytes(8, 'little'))
    for reg, value in callee_saved.items():
        uc.reg_write(reg, value)
    uc.reg_write(UC_ARM64_REG_X30, end)
    uc.reg_write(UC_ARM64_REG_SP, sp)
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
    if data:
        actual = uc.mem_read(data_end - len(data), len(data))
        assert actual == bytes.fromhex(after), (name, args, actual.hex(), after)
"#;
    let mut child = Command::new(python).args(["-c", script]).arg(DATA_END.to_string()).arg(CODE_BASE.to_string()).stdin(Stdio::piped()).spawn().unwrap();
    let mut input = std::io::BufWriter::new(child.stdin.take().unwrap());
    for byte in &compiled.code {
        write!(input, "{byte:02x}").unwrap();
    }
    writeln!(input).unwrap();
    cases(&mut |name, args, expected, before, after| {
        let expected = expected.map_or_else(|| "trap".to_owned(), |value| value.to_string());
        write!(input, "{name} {} {expected}", compiled.func_offsets[name]).unwrap();
        for value in args {
            write!(input, " {value}").unwrap();
        }
        for bytes in [before, after] {
            write!(input, "|").unwrap();
            for byte in bytes {
                write!(input, "{byte:02x}").unwrap();
            }
        }
        writeln!(input).unwrap();
    });
    input.flush().unwrap();
    drop(input);
    assert!(child.wait().unwrap().success(), "AArch64 Unicorn execution failed");
}

fn words(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn literal_tests_stop_at_the_exact_end_of_the_utf8_payload() {
    let mut source = String::new();
    let text = "abcdef0123456789";
    for n in 0..=text.len() {
        let key = &text[..n];
        for (name, op) in [("eq", "string=?"), ("pre", "string-starts-with?"), ("post", "string-ends-with?")] {
            writeln!(source, r#"(defn {name}{n} ((s String)) Bool ({op} s "{key}"))"#).unwrap();
        }
    }
    let ssa = source_to_ssa(&source);
    let compiled = Aarch64Codegen::new_hosted_relocatable(Default::default(), false).compile_module(&ssa);
    run_unicorn(&compiled, |run| {
        for n in 0..=text.len() {
            let key = &text[..n];
            for input in [key.to_owned(), format!("λ{key}"), format!("{key}λ"),
                key[1.min(n)..].to_owned(), key.replacen('a', "!", 1), format!("{}!", &key[..n.saturating_sub(1)])]
            {
                let mut data = words(&[0, input.len() as u64]);
                data.extend_from_slice(input.as_bytes());
                for (name, expected) in [("eq", input == key), ("pre", input.starts_with(key)), ("post", input.ends_with(key))] {
                    run(&format!("{name}{n}"), &[DATA_END - data.len() as u64], Some(expected as u64), &data, &data);
                }
            }
        }
    });
}

#[test]
fn checked_text_windows_read_exact_utf8_boundaries_without_a_runtime_call() {
    let ssa = source_to_ssa(r#"
        (defn size ((s String) (i USize) (j USize)) USize (string-byte-len (string-slice s i j)))
        (defn byte ((s String) (i USize) (j USize) (k USize)) U8 (string-byte-at (string-slice s i j) k))
        (defn same ((s String) (i USize) (j USize)) Bool (equal? "λx" (string-slice s i j)))
        (defn tail ((s String) (i USize) (j USize)) Bool (string-ends-with? (string-slice s i j) "x"))
    "#);
    let compiled = Aarch64Codegen::new_hosted_relocatable(Default::default(), false).compile_module(&ssa);
    run_unicorn(&compiled, |run| {
        let input = "!λx";
        let mut data = words(&[0, input.len() as u64]);
        data.extend_from_slice(input.as_bytes());
        let base = DATA_END - data.len() as u64;
        for (lo, hi) in [(0, 4), (1, 4), (1, 3), (3, 4), (4, 4), (1, 1)] {
            let s = &input[lo..hi];
            let args = [base, lo as u64, hi as u64];
            run("size", &args, Some(s.len() as u64), &data, &data);
            run("same", &args, Some(u64::from(s == "λx")), &data, &data);
            run("tail", &args, Some(u64::from(s.ends_with('x'))), &data, &data);
            for (i, byte) in s.bytes().enumerate() {
                run("byte", &[base, lo as u64, hi as u64, i as u64], Some(u64::from(byte)), &data, &data);
            }
        }
    });
}

#[test]
fn decimal_windows_mask_the_prefix_and_stop_at_the_last_mapped_byte() {
    let ssa = source_to_ssa(r#"
        (defn whole ((s String)) I64 (string->i64 s))
        (defn integer ((s String) (i USize) (j USize)) I64 (string->i64 (string-slice s i j)))
        (defn float-window ((s String) (i USize) (j USize)) F64 (string->f64 (string-slice s i j)))
    "#);
    let mut compiled = Aarch64Codegen::new_hosted_relocatable(Default::default(), false).compile_module(&ssa);
    let push = compiled.code.len();
    compiled.code.extend([0xf900_0012u32, 0xaa00_03f2, 0xd65f_03c0].into_iter().flat_map(u32::to_le_bytes));
    for name in ["whole", "integer", "float-window"] {
        let start = compiled.func_offsets[name];
        let mut calls = compiled.code[start..push].chunks_exact_mut(4)
            .take_while(|word| *word != 0xd65f_03c0u32.to_le_bytes())
            .enumerate().filter(|(_, word)| **word == 0x9400_0000u32.to_le_bytes());
        let (index, entry) = calls.next().unwrap();
        let delta = (push - start) / 4 - index;
        entry.copy_from_slice(&(0x9400_0000 | delta as u32).to_le_bytes());
        let (_, slow) = calls.next().unwrap();
        slow.copy_from_slice(&0xd420_0000u32.to_le_bytes());
        let (_, pop) = calls.next().unwrap();
        pop.copy_from_slice(&0xf940_0252u32.to_le_bytes());
    }
    run_unicorn(&compiled, |run| {
        for prefix in ["", "λ", "!!12345678"] {
            for text in ["0", "42", "123", "0909", "12345", "654321", "1000000", "99999999", "", "123456789", "5/", "9:", "λ", "-1", "+42", "-0", "+", "-", "--2", "-99999999", "+123456789"] {
                let len = prefix.len() + text.len();
                let mut data = words(&[0, len as u64]);
                data.extend_from_slice(prefix.as_bytes());
                data.extend_from_slice(text.as_bytes());
                let args = [DATA_END - data.len() as u64, prefix.len() as u64, len as u64];
                let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
                let n = text.parse::<i64>().ok().filter(|_| digits.len() <= 8).map(|n| n as u64);
                if prefix.is_empty() { run("whole", &args[..1], n, &data, &data); }
                run("integer", &args, n, &data, &data);
                run("float-window", &args, n.map(|_| text.parse::<f64>().unwrap().to_bits()), &data, &data);
                run("integer", &[args[0], u64::MAX, args[2]], None, &data, &data);
                run("integer", &[args[0], args[2], args[2] + 1], None, &data, &data);
            }
        }
    });
}

#[test]
fn literal_search_covers_every_packet_edge_and_stops_at_the_protected_page() {
    let mut source = String::new();
    let keys = ["", "x", "xx", "xy", "λ", "\\x00"];
    for (n, key) in keys.iter().enumerate() {
        writeln!(source, r#"
            (defn find{n} ((s String)) I64 (string-index-of s "{key}"))
            (defn has{n} ((s String) (i USize) (j USize)) Bool (string-contains? (string-slice s i j) "{key}"))
            (defn offset{n} ((s String) (i USize) (j USize)) I64 (string-index-of (string-slice s i j) "{key}"))
        "#).unwrap();
    }
    let compiled = Aarch64Codegen::new_hosted_relocatable(Default::default(), false).compile_module(&source_to_ssa(&source));
    run_unicorn(&compiled, |run| {
        for (n, key) in keys.iter().enumerate() {
            let key = key.replace("\\x00", "\0");
            for prefix in (0..=35).chain([62, 63, 64, 65, 1023]) {
                let padding = "a".repeat(prefix);
                for input in [padding.clone(), format!("{padding}{key}"), format!("{padding}{key}bb{key}xxxyλ")] {
                    let mut data = words(&[0, input.len() as u64]);
                    data.extend_from_slice(input.as_bytes());
                    let ptr = DATA_END - data.len() as u64;
                    let index = |s: &str| Some(s.find(&key).map_or(u64::MAX, |i| i as u64));
                    run(&format!("find{n}"), &[ptr], index(&input), &data, &data);
                    for (lo, hi) in [(0, prefix), (prefix / 2, input.len()), (prefix, prefix)] {
                        let args = [ptr, lo as u64, hi as u64];
                        let window = &input[lo..hi];
                        run(&format!("has{n}"), &args, Some(u64::from(window.contains(&key))), &data, &data);
                        run(&format!("offset{n}"), &args, index(window), &data, &data);
                    }
                }
            }
        }
    });
}

#[test]
fn string_byte_scans_use_inline_payload_and_single_word_parameters() {
    let ssa = source_to_ssa(r#"
        (defn sum-text ((s String)) USize
          (let ((bytes (string->bytes s)))
            (loop ((i 0usize) (acc 18446744073709551610usize))
              (if (< i (buffer-length bytes))
                  (recur (+ i 1usize) (+ acc (as-usize (buffer-ref bytes i)))) acc))))
        (defn count ((s String) (byte U8)) USize
          (loop ((i 0usize) (n 11usize))
            (if (< i (string-byte-len s))
                (recur (+ i 1usize) (+ n (if (= byte (string-byte-at s i)) 1usize 0usize))) n)))
        (defn find ((s String) (byte U8)) USize
          (let ((n (string-byte-len s)))
            (loop ((i 0usize))
              (if (< i n) (if (= byte (string-byte-at s i)) i (recur (+ i 1usize))) n))))
        (defn bounded ((s String) (byte U8) (lo USize) (hi USize)) USize
          (loop ((i lo)) (if (< i hi) (if (= byte (string-byte-at s i)) i (recur (+ i 1usize))) hi)))
        (defn same ((a String) (b String)) Bool (string=? a b))
    "#);
    let compiled = Aarch64Codegen::new_hosted_relocatable(Default::default(), false).compile_module(&ssa);
    run_unicorn(&compiled, |run| {
        for n in [0, 1, 15, 16, 17, 31, 32, 33, 255, 1023, 4079] {
            let mut data = words(&[0, n]);
            data.resize(16 + n as usize, b'x');
            let addr = DATA_END - data.len() as u64;
            run("same", &[addr, addr], Some(1), &data, &data);
            run("count", &[addr, 120], Some(n + 11), &data, &data);
            run("sum-text", &[addr], Some((n * 120).wrapping_sub(6)), &data, &data);
            run("find", &[addr, 0], Some(n), &data, &data);
            for start in [0, n / 3, n, n + 1] {
                run("bounded", &[addr, 0, start, n], Some(n), &data, &data);
                run("bounded", &[addr, 120, start, n], Some(start.min(n)), &data, &data);
            }
            if n > 0 {
                *data.last_mut().unwrap() = 0;
                run("find", &[addr, 0], Some(n - 1), &data, &data);
                run("bounded", &[addr, 0, n / 3, n], Some(n - 1), &data, &data);
                run("bounded", &[addr, 0, n / 3, n - 1], Some(n - 1), &data, &data);
                run("count", &[addr, 0], Some(12), &data, &data);
                run("sum-text", &[addr], Some(((n - 1) * 120).wrapping_sub(6)), &data, &data);
            }
        }
    });
}

#[test]
fn hosted_packed_fill_ends_at_the_nursery_limit() {
    use flisp_gc::{BuiltInDescs, SpaceKind, nursery::AllocationWindow, object::make_header};
    use std::mem::offset_of;
    let ssa = source_to_ssa(r#"
        (defn bytes ((n USize) (seed U8)) (Buffer U8) (make-buffer n seed))
        (defn halves ((n USize) (seed U16)) (Buffer U16) (make-buffer n seed))
        (defn words ((n USize) (seed U32)) (Buffer U32) (make-buffer n seed))
        (defn quads ((n USize) (seed U64)) (Buffer U64) (make-buffer n seed))
        (defn zeros ((n USize)) (Buffer U64) (make-zeroed-buffer n))
        (defn fixed ((seed U32)) (Buffer U32) (make-buffer 11usize seed))
        (defn seal ((n USize) (seed U8)) String (bytes->string (make-buffer n seed)))
    "#);
    let mut compiled = Aarch64Codegen::new_hosted_relocatable(Default::default(), false).compile_module(&ssa);
    let functions = [
        ("bytes", BuiltInDescs::BUF_U8, 1usize), ("halves", BuiltInDescs::BUF_PACKED16, 2),
        ("words", BuiltInDescs::BUF_PACKED32, 4), ("quads", BuiltInDescs::BUF_U64, 8),
        ("zeros", BuiltInDescs::BUF_U64, 8), ("fixed", BuiltInDescs::BUF_PACKED32, 4),
        ("seal", BuiltInDescs::BUF_U8, 1),
    ];
    let window = DATA_END - 4096;
    assert_eq!(window & 0xffff, 0);
    let load_window = 0xd2a0_0000 | ((window >> 16) as u32) << 5;
    let push = compiled.code.len();
    compiled.code.extend([0xf900_0012, 0xaa00_03f2, load_window, 0xd65f_03c0].into_iter().flat_map(u32::to_le_bytes));
    for (name, _, _) in functions {
        let start = compiled.func_offsets[name];
        let mut calls = compiled.code[start..push].chunks_exact_mut(4)
            .take_while(|word| *word != 0xd65f_03c0u32.to_le_bytes())
            .enumerate().filter(|(_, word)| **word == 0x9400_0000u32.to_le_bytes());
        let (index, entry) = calls.next().unwrap();
        if name == "seal" {
            let delta = (push - start) / 4 - index;
            entry.copy_from_slice(&(0x9400_0000 | delta as u32).to_le_bytes());
            let (_, pop) = calls.last().unwrap();
            pop.copy_from_slice(&0xf940_0252u32.to_le_bytes());
        } else {
            entry.copy_from_slice(&load_window.to_le_bytes());
        }
    }
    run_unicorn(&compiled, |run| {
        for (name, desc, stride) in functions {
            let seed = match name { "zeros" => 0u64, "seal" => 65, _ => 0x9182_a3b4_c5d6_e7f8 };
            for n in [0, 1, 2, 3, 7, 8, 9, 11, 16, 17, 31, 32, 256 / stride] {
                if name == "fixed" && n != 11 || name == "seal" && n > 32 { continue; }
                let size = 16 + (n * stride).next_multiple_of(8);
                let ptr = DATA_END - size as u64;
                let mut data = vec![0; 4096];
                let put = |data: &mut [u8], offset, val: u64| data[offset..offset + 8].copy_from_slice(&val.to_le_bytes());
                put(&mut data, offset_of!(AllocationWindow, cursor), ptr);
                put(&mut data, offset_of!(AllocationWindow, limit), DATA_END);
                put(&mut data, offset_of!(AllocationWindow, cutoff), 8192);
                data[4096 - size - 8..].fill(0xa5);
                let mut after = data.clone();
                put(&mut after, offset_of!(AllocationWindow, cursor), DATA_END);
                let counter = AllocationWindow::buffer_counter(desc);
                put(&mut after, counter, 1);
                put(&mut after, counter + 8, size as u64);
                let header = if name == "seal" { BuiltInDescs::STRING } else { desc };
                put(&mut after, 4096 - size, make_header(header, SpaceKind::Nursery, 0));
                put(&mut after, 4096 - size + 8, n as u64);
                for lane in after[4096 - size + 16..].chunks_exact_mut(stride) {
                    lane.copy_from_slice(&seed.to_le_bytes()[..stride]);
                }
                let args = if name == "fixed" { [seed, 0] } else { [n as u64, seed] };
                run(name, &args, Some(ptr), &data, &after);
            }
        }
    });
}

#[test]
fn hosted_field_store_filters_young_and_already_remembered_records() {
    let ssa = source_to_ssa(r#"
        (record Boxed (mut name String))
        (defn assign ((r Boxed) (s String)) U64
          (set-Boxed-name! r s)
          42u64)
    "#);
    let compiled = Aarch64Codegen::new_hosted_relocatable(Default::default(), false).compile_module(&ssa);
    run_unicorn(&compiled, |run| {
        use flisp_gc::{BuiltInDescs, SpaceKind, inline_shape, object::{HEADER_REMEMBERED_BIT, make_header}};
        for space in [SpaceKind::Nursery, SpaceKind::Immix, SpaceKind::LargeObject] {
            let mut h = make_header(BuiltInDescs::NATIVE_RECORD, space, 2) | inline_shape(1, 1).unwrap();
            if space != SpaceKind::Nursery { h |= HEADER_REMEMBERED_BIT; }
            let s = make_header(BuiltInDescs::STRING, SpaceKind::Nursery, 0);
            run("assign", &[DATA_END - 32, DATA_END - 16], Some(42),
                &words(&[h, 0, s, 0]), &words(&[h, DATA_END - 16, s, 0]));
        }
    });
}

#[test]
fn byte_classification_preserves_every_input_and_wide_or_shared_results() {
    let ssa = source_to_ssa(r#"
        (defn classify ((xs (ReadSlice U8))) U64
          (loop ((i 0usize) (acc 0u64))
            (if (< i (length xs))
                (let* ((code (as-u64 (ref xs i))) (digit (- code 48u64))
                       (v (if (< digit 10u64) digit (+ (bit-and (- code 65u64) 223u64) 10u64))))
                  (recur (+ i 1usize) (+ (* acc 31u64) v))) acc)))
        (defn shared ((xs (ReadSlice U8))) U64
          (loop ((i 0usize) (acc 0u64))
            (if (< i (length xs))
                (let* ((x (as-u64 (ref xs i))) (a (- x 48u64))
                       (b (if (< a 10u64) a (+ (bit-and (- x 65u64) 223u64) 10u64))))
                  (recur (+ i 1usize) (+ acc (+ a b)))) acc)))
        (defn packed ((xs (ReadSlice U8))) U64
          (loop ((i 0usize) (acc 0u64))
            (if (< i (length xs))
                (let* ((x (as-u16 (ref xs i))) (a (shr x 4u32)) (b (bit-and x 15u16))
                       (hi (+ a (if (< a 10u16) 48u16 87u16)))
                       (lo (+ b (if (< b 10u16) 48u16 87u16)))
                       (pair (bit-or (shl hi 8u32) lo)))
                  (recur (+ i 1usize) (+ (* acc 37u64) (as-u64 pair)))) acc)))
        (defn wide ((xs (ReadSlice U8))) U64
          (loop ((i 0usize) (acc 0u64))
            (if (< i (length xs))
                (let* ((x (as-u64 (ref xs i))) (a (- x 48u64))
                       (b (if (< a 10u64) a (+ (bit-and (- x 65u64) 223u64) 100u64))))
                  (recur (+ i 1usize) (+ acc b))) acc)))
    "#);
    let compiled = Aarch64Codegen::new().compile_module(&ssa);
    let classify = |b: u8, base: u64| {
        if b.is_ascii_digit() { u64::from(b - b'0') }
        else { u64::from(b.wrapping_sub(b'A') & 0xdf) + base }
    };
    let table: Vec<_> = (0..=255).map(|b| classify(b, 10) as u8).collect();
    assert_eq!(compiled.code.windows(256).filter(|w| *w == table).count(), 1);
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    let jit = flisp_codegen::JitModule::compile(&ssa).unwrap();
    let input: Vec<_> = (0..=255).collect();
    let check = |run: &mut ArmCase<'_>| {
        for n in 0..=input.len() {
            let bytes = &input[..n];
            let mut hash = 0u64;
            let mut shared = 0u64;
            let mut packed = 0u64;
            let mut wide = 0u64;
            for &b in bytes {
                hash = hash.wrapping_mul(31).wrapping_add(classify(b, 10));
                shared = shared.wrapping_add(u64::from(b)).wrapping_sub(48).wrapping_add(classify(b, 10));
                let digits = b"0123456789abcdef";
                let pair = u16::from_be_bytes([digits[(b >> 4) as usize], digits[(b & 15) as usize]]);
                packed = packed.wrapping_mul(37).wrapping_add(u64::from(pair));
                wide += classify(b, 100);
            }
            for (name, value) in [("classify", hash), ("shared", shared), ("wide", wide), ("packed", packed)] {
                run(name, &[DATA_END - n as u64, n as u64], Some(value), bytes, bytes);
            }
        }
    };
    run_unicorn(&compiled, check);
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    {
        assert_eq!(jit.machine_code().windows(256).filter(|w| *w == table).count(), 1);
        check(&mut |name, _, expected, bytes, _| {
            assert_eq!(unsafe { jit.call_slice_u8_to_u64(name, bytes) }, expected, "{name} n={}", bytes.len());
        });
    }
}

#[test]
fn neon_copies_keep_scalar_dependencies_and_never_read_past_the_window() {
    let ssa = source_to_ssa(r#"
        (defn halves ((b (Buffer U16)) (lo USize) (hi USize) (seed U16)) U64
          (loop ((i lo))
            (if (< i hi) (begin (buffer-set! b i seed) (recur (+ i 1usize))) 42u64)))
        (defn quads ((b (Buffer U64)) (lo USize) (hi USize) (seed U64)) U64
          (loop ((i hi))
            (if (> i lo) (let ((j (- i 1usize))) (buffer-set! b j seed) (recur j)) 42u64)))
        (defn zero ((b (Buffer String)) (lo USize) (hi USize)) U64
          (loop ((i lo))
            (if (< i hi) (begin (buffer-clear! b i) (recur (+ i 1usize))) 42u64)))
        (defn forward ((b (Buffer U8)) (src USize) (dst USize) (n USize)) U64
          (loop ((i 0usize))
            (if (< i n)
                (begin (buffer-set! b (+ dst i) (buffer-ref b (+ src i))) (recur (+ i 1usize)))
                42u64)))
        (defn backward ((b (Buffer U32)) (src USize) (dst USize) (n USize)) U64
          (loop ((i n))
            (if (> i 0usize)
                (let ((j (- i 1usize)))
                  (buffer-set! b (+ dst j) (buffer-ref b (+ src j)))
                  (recur j))
                42u64)))
    "#);
    let push = [0xf900_0012u32, 0xaa00_03f2, 0xd65f_03c0];
    let pop = [0xf940_0252u32, 0xd65f_03c0];
    let symbols = flisp_codegen::RuntimeSymbols {
        rt_shadow_push: CODE_BASE,
        rt_shadow_pop: CODE_BASE + size_of_val(&push),
        ..Default::default()
    };
    let mut compiled = Aarch64Codegen::new_with_runtime(symbols, Default::default()).compile_module(&ssa);
    let prefix = push.into_iter().chain(pop).flat_map(u32::to_le_bytes);
    for offset in compiled.func_offsets.values_mut() {
        *offset += size_of_val(&push) + size_of_val(&pop);
    }
    compiled.code.splice(..0, prefix);
    assert!(has_encoding(&compiled, "forward", u32::MAX, 0x3cdf_0141));
    assert!(has_encoding(&compiled, "backward", u32::MAX, 0x3dc0_0141));
    run_unicorn(&compiled, |run| {
        for (name, stride, seed) in [("halves", 2, 0xabcd_u64), ("quads", 8, 0x8070_6050_4030_2010), ("zero", 8, 0)] {
            assert!(has_encoding(&compiled, name, u32::MAX, 0xac81_0140));
            for n in 0..=81 {
                let mut before = words(&[0, (n + 3) as u64]);
                before.resize(16 + (n + 3) * stride, 0xdd);
                let mut after = before.clone();
                for word in after[16 + 3 * stride..].chunks_exact_mut(stride) {
                    word.copy_from_slice(&seed.to_le_bytes()[..stride]);
                }
                let args = [DATA_END - before.len() as u64, 3, (n + 3) as u64, seed];
                run(name, &args[..if seed == 0 { 3 } else { 4 }], Some(42), &before, &after);
            }
        }
        for (name, stride) in [("forward", 1), ("backward", 4)] {
            for n in (0..=34).chain([47, 48, 49, 127, 128, 129]) {
                for (src, dst) in [(0, 1), (3, 0), (1, 1), (0, n + 1), (n, 0)] {
                    let len = n + src.max(dst);
                    let mut before = words(&[0, len as u64]);
                    before.extend((0..len * stride).map(|i| i as u8));
                    let mut after = before.clone();
                    for k in 0..n {
                        let i = if name == "forward" { k } else { n - k - 1 };
                        let start = 16 + (src + i) * stride;
                        after.copy_within(start..start + stride, 16 + (dst + i) * stride);
                    }
                    let base = DATA_END - before.len() as u64;
                    run(name, &[base, src as u64, dst as u64, n as u64], Some(42), &before, &after);
                }
            }
        }
    });
}

#[test]
fn neon_byte_map_preserves_sentinels_and_uses_unsigned_wrapping_lanes() {
    let ssa = source_to_ssa(r#"
        (defn replace ((s String) (out (Buffer U8)) (target U8) (to U8)) USize
          (let ((n (string-byte-len s)))
            (if (= n (buffer-length out))
                (loop ((i 0usize))
                  (if (< i n)
                      (let ((b (string-byte-at s i)))
                        (buffer-set! out i (if (= target b) to b))
                        (recur (+ i 1usize))) n))
                0usize)))
        (defn convert ((s String) (out (Buffer U8))) USize
          (let ((n (string-byte-len s)))
            (if (= n (buffer-length out))
                (loop ((i 0usize))
                  (if (< i n)
                      (let ((b (string-byte-at s i)))
                        (buffer-set! out i (if (< (- b 97u8) 26u8) (- b 32u8) b))
                        (recur (+ i 1usize))) n))
                0usize)))
    "#);
    let compiled = Aarch64Codegen::new_with_runtime(Default::default(), Default::default()).compile_module(&ssa);
    assert!(has_encoding(&compiled, "convert", u32::MAX, 0x6e21_3461));
    assert!(has_encoding(&compiled, "replace", u32::MAX, 0x6ea1_1c60));
    run_unicorn(&compiled, |run| {
        for n in (0..=34).chain([47, 48, 49, 255, 256, 257]) {
            let src: Vec<_> = b"_abcdefghijklmnopqrstuvwxyz{AZ09-".iter().copied().cycle().take(n).collect();
            let mut before = words(&[0, n as u64]);
            before.extend_from_slice(&src);
            before.resize(before.len().next_multiple_of(8), 0x55);
            let offset = before.len();
            before.extend(words(&[0, n as u64]));
            let mut after = before.clone();
            after.extend(src.to_ascii_uppercase());
            before.resize(after.len(), 0xa5);
            let base = DATA_END - before.len() as u64;
            run("convert", &[base, base + offset as u64], Some(n as u64), &before, &after);
            for (target, to) in [(b'_', 0), (b'z', 255), (b'a', b'a'), (b'x', b'y')] {
                for (out, &b) in after[offset + 16..].iter_mut().zip(&src) {
                    *out = if b == target { to } else { b };
                }
                run("replace", &[base, base + offset as u64, target.into(), to.into()], Some(n as u64), &before, &after);
            }
        }
    });
}

#[test]
fn neon_vector_packed_reductions_and_ordered_maps() {
    let ssa = source_to_ssa(r#"
        (defn pairs ((xs (ReadSlice U64))) U64
          (loop ((i 0usize) (a 17u64))
            (if (< (+ i 1) (length xs))
              (recur (+ i 2) (+ a (* (ref xs i) (ref xs (+ i 1))))) a)))
        (defn quads ((xs (ReadSlice U64))) U64
          (loop ((i 0usize) (a 19u64))
            (if (< (+ i 3) (length xs))
              (recur (+ i 4) (bit-xor a (- (ref xs (+ i 3)) (ref xs (+ i 1))))) a)))
        (defn squares ((xs (ReadSlice U64))) U64
          (loop ((i 0usize) (a 11u64))
            (if (< i (length xs))
              (let ((x (ref xs i))) (recur (+ i 1) (+ a (* x x)))) a)))
        (defn dot ((xs (ReadSlice U64)) (ys (ReadSlice U64))) U64
          (if (= (length xs) (length ys))
            (loop ((i 0usize) (a 23u64))
              (if (< i (length xs))
                (recur (+ i 1) (+ a (* (ref xs i) (ref ys i)))) a)) 47u64))
        (defn forward ((dst (Slice U64)) (src (ReadSlice U64)) (k U64) (b U64)) Unit
          (loop ((i 0usize))
            (if (< i (length src))
              (begin (set! dst i (+ (* k (ref src i)) b)) (recur (+ i 1))) ())))
    "#);
    let compiled = Aarch64Codegen::new().compile_module(&ssa);
    for (name, mask, encoding) in [
        ("pairs", 0xffff_fc00, 0x4cdf_8c00),
        ("quads", 0xffff_fc00, 0x4cdf_0c00),
        ("squares", 0xffe0_fc00, 0x2ea0_c000),
        ("dot", 0xffe0_fc00, 0x2ea0_8000),
        ("forward", 0xffc0_0000, 0x3d80_0000),
    ] {
        assert!(has_encoding(&compiled, name, mask, encoding), "{name}: missing {encoding:#010x}");
    }
    let factor = 0xfeed_1234_fbaa_7125u64;
    let values: Vec<_> = (1..=80u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
    run_unicorn(&compiled, |run| {
        for n in (0..=19usize).chain([31, 32, 33]) {
            let xs = &values[..n];
            let input = words(xs);
            let ptr = DATA_END - input.len() as u64;
            let pairs = xs.chunks_exact(2).fold(17u64, |a, x| a.wrapping_add(x[0].wrapping_mul(x[1])));
            let quads = xs.chunks_exact(4).fold(19, |a, x| a ^ x[3].wrapping_sub(x[1]));
            let squares = xs.iter().fold(11u64, |a, x| a.wrapping_add(x.wrapping_mul(*x)));
            for (name, expected) in [("pairs", pairs), ("quads", quads), ("squares", squares)] {
                run(name, &[ptr, n as u64], Some(expected), &input, &input);
            }
            let data = words(&values[..n + 1]);
            let dot = xs.iter().zip(&values[1..]).fold(23u64, |a, (x, y)| a.wrapping_add(x.wrapping_mul(*y)));
            run("dot", &[ptr, n as u64, ptr - 8, n as u64], Some(dot), &data, &data);
            run("dot", &[ptr, n as u64, ptr - 8, n as u64 + 1], Some(47), &data, &data);
            for (dst, src, len) in [(0, 0, n), (0, 1, n), (1, 0, n), (n + 1, 0, n), (0, n + 1, n.saturating_sub(1))] {
                let mut expected = values[..n + dst.max(src) + 1].to_vec();
                let before = words(&expected);
                let base = DATA_END - before.len() as u64;
                for i in 0..len {
                    expected[dst + i] = expected[src + i].wrapping_mul(factor).wrapping_add(13);
                }
                run("forward", &[base + dst as u64 * 8, len as u64, base + src as u64 * 8, n as u64, factor, 13],
                    (len == n).then_some(0), &before, &words(&expected));
            }
        }
    });
    let runtime = Aarch64Codegen::new_with_runtime(Default::default(), Default::default()).compile_module(&ssa);
    run_unicorn(&runtime, |run| {
        let ptr = DATA_END - 8 * 17;
        let mut input = vec![0, 17, ptr];
        input.extend_from_slice(&values[..17]);
        let before = words(&input);
        for x in &mut input[3..] {
            *x = x.wrapping_mul(factor).wrapping_add(11);
        }
        run("forward", &[ptr - 24, ptr - 24, factor, 11], Some(0), &before, &words(&input));
    });
}

#[test]
fn neon_vector_integer_widths_shifts_and_runtime_seeds() {
    let mut src = String::new();
    let widths = [("I8", 8), ("U8", 8), ("I16", 16), ("U16", 16), ("I32", 32), ("U32", 32), ("I64", 64), ("U64", 64)];
    for (ty, _) in widths {
        let suffix = ty.to_ascii_lowercase();
        writeln!(src, r#"
            (defn mix-{suffix} ((xs (ReadSlice {ty})) (seed {ty}) (k {ty})) {ty}
              (loop ((i 0usize) (a seed))
                (if (< i (length xs))
                  (let* ((v (ref xs i)) (lo (shr v 2u32)) (hi (shl (* v k) 1u32)))
                    (recur (+ i 1) (+ a (if (< v k) lo hi)))) a)))
        "#).unwrap();
    }
    src.push_str(r#"
        (defn product ((xs (ReadSlice U64)) (seed U64)) U64
          (loop ((i 0usize) (a seed))
            (if (< i (length xs)) (recur (+ i 1) (* a (bit-or (ref xs i) 1u64))) a)))
        (defn bits ((xs (ReadSlice U16)) (seed U16)) U16
          (loop ((i 0usize) (a seed))
            (if (< i (length xs)) (recur (+ i 1) (bit-and a (bit-or (ref xs i) 4096u16))) a)))
        (defn any-bit ((xs (ReadSlice I8)) (seed I8)) I8
          (loop ((i 0usize) (a seed))
            (if (< i (length xs)) (recur (+ i 1) (bit-or a (ref xs i))) a)))
        (defn many ((xs (ReadSlice U32)) (a U32) (b U32) (c U32) (d U32) (e U32) (f U32)
                   (g U32) (h U32) (i U32) (j U32) (k U32) (seed U32)) U32
          (loop ((idx 0usize) (total seed))
            (if (< idx (length xs))
              (recur (+ idx 1) (bit-xor total (+ (* (ref xs idx) k) j))) total)))
    "#);
    let compiled = Aarch64Codegen::new().compile_module(&source_to_ssa(&src));
    for (ty, bits) in widths {
        let name = format!("mix-{}", ty.to_ascii_lowercase());
        let size = (bits / 8u32).trailing_zeros();
        assert!(has_encoding(&compiled, &name, 0xffe0_fc00, 0x4e20_3400 | (size << 22)), "{name}");
    }
    for name in ["product", "bits", "any-bit", "many"] {
        assert!(has_encoding(&compiled, name, 0xffc0_0000, 0x3dc0_0000), "{name}");
    }
    run_unicorn(&compiled, |run| {
        let input: Vec<_> = (1..=80u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        for (ty, bits) in widths {
            let name = format!("mix-{}", ty.to_ascii_lowercase());
            let bytes = (bits / 8) as usize;
            let mask = u64::MAX >> (64 - bits);
            let extend = |v: u64| if ty.starts_with('I') && v & (1 << (bits - 1)) != 0 { v | !mask } else { v & mask };
            let seed = mask - 11;
            let k = 53;
            for n in [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
                let data: Vec<_> = input[..n].iter().flat_map(|x| x.to_le_bytes().into_iter().take(bytes)).collect();
                let expected = input[..n].iter().fold(seed, |a, &x| {
                    let v = extend(x);
                    let signed = ty.starts_with('I');
                    let less = if signed { (v as i64) < k as i64 } else { v < k };
                    let term = if !less { v.wrapping_mul(k) << 1 } else if signed { ((v as i64) >> 2) as u64 } else { v >> 2 };
                    a.wrapping_add(term)
                });
                run(&name, &[DATA_END - data.len() as u64, n as u64, seed, k], Some(extend(expected)), &data, &data);
            }
        }
        let data = words(&input);
        for n in [0, 1, 2, 3, 5, 8, 9, 15, 16, 17, 63, 64, 65] {
            let xs = &data[..n * 8];
            let product = input[..n].iter().fold(7u64, |a, x| a.wrapping_mul(x | 1));
            run("product", &[DATA_END - xs.len() as u64, n as u64, 7], Some(product), xs, xs);
            let xs = &data[..n * 2];
            let bits = xs.chunks_exact(2).fold(0xfff3u16, |a, x| a & (u16::from_le_bytes([x[0], x[1]]) | 4096));
            run("bits", &[DATA_END - xs.len() as u64, n as u64, 0xfff3], Some(bits.into()), xs, xs);
            let xs = &data[..n];
            let any = xs.iter().fold(1i8, |a, x| a | *x as i8);
            run("any-bit", &[DATA_END - n as u64, n as u64, 1], Some(any as u64), xs, xs);
            let xs = &data[..n * 4];
            let mixed = xs.chunks_exact(4).fold(11u32, |a, x| a ^ u32::from_le_bytes(x.try_into().unwrap()).wrapping_mul(17).wrapping_add(9));
            run("many", &[DATA_END - xs.len() as u64, n as u64, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 11], Some(mixed.into()), xs, xs);
        }
    });
}

#[test]
fn neon_vector_backward_aliases_and_strict_float_maps() {
    let ssa = source_to_ssa(r#"
        (defn reverse ((src (ReadSlice U32)) (dst (Slice U32)) (k U32)) Unit
          (loop ((i (length src)))
            (if (> i 0usize)
              (let ((j (- i 1usize)))
                (set! dst j (+ (ref dst j) (* (ref src j) k)))
                (recur j)) ())))
        (defn scale ((xs (Slice F32)) (k F32) (b F32)) Unit
          (loop ((i 0usize))
            (if (< i (length xs))
              (begin (set! xs i (+ (* (ref xs i) k) b)) (recur (+ i 1))) ())))
        (defn negative ((xs (Slice F64))) Unit
          (loop ((i 0usize))
            (if (< i (length xs))
              (begin (set! xs i (fneg (fabs (ref xs i)))) (recur (+ i 1))) ())))
        (defn divide ((dst (Slice F64)) (src (ReadSlice F64)) (k F64)) Unit
          (loop ((i 0usize))
            (if (< i (length src))
              (begin (set! dst i (/ (- (ref src i) 0.0f64) k)) (recur (+ i 1))) ())))
    "#);
    let compiled = Aarch64Codegen::new().compile_module(&ssa);
    for (name, encoding) in [("reverse", 0x4ea0_9c00), ("scale", 0x6e20_dc00), ("scale", 0x4e20_d400), ("divide", 0x6e60_fc00), ("negative", 0x6e20_1c00)] {
        assert!(has_encoding(&compiled, name, 0xffe0_fc00, encoding), "{name}: missing {encoding:#010x}");
    }
    run_unicorn(&compiled, |run| {
        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
            for (dst, src) in [(0, 0), (1, 0), (0, 1), (0, n + 2)] {
                let mut values: Vec<_> = (0..n + src.max(dst) + 1).map(|i| i as u32 + 3).collect();
                let before: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
                let base = DATA_END - before.len() as u64;
                for i in (0..n).rev() {
                    values[dst + i] = values[dst + i].wrapping_add(values[src + i].wrapping_mul(13));
                }
                let after: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
                run("reverse", &[base + 4 * src as u64, n as u64, base + 4 * dst as u64, n as u64, 13], Some(0), &before, &after);
            }
            let k = 1.0f32 - f32::EPSILON;
            let xs = [1.0f32 + f32::EPSILON, -0.0, 17.125, f32::INFINITY];
            let values = xs.iter().copied().cycle().take(n);
            let before: Vec<_> = values.clone().flat_map(f32::to_le_bytes).collect();
            let after: Vec<_> = values.flat_map(|x| (x * k - 1.0).to_le_bytes()).collect();
            run("scale", &[DATA_END - before.len() as u64, n as u64, k.to_bits().into(), (-1f32).to_bits().into()], Some(0), &before, &after);
            let bits = [0u64, 0x7ff0_1234_5678_1234, 0x8000_0000_0000_0000, 0xfff8_1234_5678_1234];
            let values = bits.iter().copied().cycle().take(n);
            let before: Vec<_> = values.clone().flat_map(u64::to_le_bytes).collect();
            let after: Vec<_> = values.flat_map(|x| (x | (1 << 63)).to_le_bytes()).collect();
            run("negative", &[DATA_END - before.len() as u64, n as u64], Some(0), &before, &after);
            let ys = [-0.0f64, f64::MIN_POSITIVE, -1.0, f64::INFINITY, 17.0];
            let values = ys.iter().copied().cycle().take(n);
            let before: Vec<_> = values.clone().flat_map(f64::to_le_bytes).collect();
            let after: Vec<_> = values.flat_map(|x| ((x - 0.0) / -3.0).to_le_bytes()).collect();
            let ptr = DATA_END - before.len() as u64;
            run("divide", &[ptr, n as u64, ptr, n as u64, (-3f64).to_bits()], Some(0), &before, &after);
        }
    });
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
