use flisp_codegen::emit_wasm;
use flisp_common::{DiagnosticBag, EffectSet, OriginId, OriginTable, SourceMap, SymbolInterner};
use flisp_expand::{ExpandConfig, load_and_expand_graph};
use flisp_ir::{
    BasicBlock, BindingId, BlockId, EntryConvention, FloatWidth, FuncId, InstOp, IntWidth, Intrinsic,
    SsaConst, SsaFunction, SsaInst, SsaModule, Terminator, Type, ValueId,
};
use flisp_opt::{OptConfig, lower_to_ssa, monomorphize_module, optimize_ssa_module, partial_eval_module};
use flisp_types::TypeChecker;
use std::io::{ErrorKind, Write};
use std::process::{Command, Stdio};

const I8: Type = Type::Int(IntWidth::I8);
const I32: Type = Type::Int(IntWidth::I32);
const I64: Type = Type::Int(IntWidth::I64);
const U8: Type = Type::Int(IntWidth::U8);
const U32: Type = Type::Int(IntWidth::U32);
const U64: Type = Type::Int(IntWidth::U64);
const F32: Type = Type::Float(FloatWidth::F32);
const F64: Type = Type::Float(FloatWidth::F64);
const BOOL: Type = Type::Bool;
const UNIT: Type = Type::Unit;
const USIZE: Type = Type::Int(IntWidth::USize);

fn engine_check(module: &SsaModule, assertions: &str) {
    let wasm = emit_wasm(module, &[], &SymbolInterner::new(), None).unwrap();
    engine_check_bytes(&wasm, assertions);
}

fn engine_check_bytes(wasm: &[u8], assertions: &str) {
    let prelude = r#"
        const assert = require('node:assert/strict');
        const wasm = new WebAssembly.Module(require('node:fs').readFileSync(0));
        assert.deepEqual(WebAssembly.Module.imports(wasm), []);
        const f = new WebAssembly.Instance(wasm).exports;
        const traps = action => assert.throws(action, WebAssembly.RuntimeError);
        const raises = action => assert.throws(action, WebAssembly.Exception);
    "#;
    let spawn = Command::new("node")
        .args(["-e", &format!("{prelude}\n{assertions}")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut node = match spawn {
        Ok(node) => node,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            eprintln!("Skipping WebAssembly execution: Node.js is not installed");
            return;
        }
        Err(err) => panic!("Could not launch Node.js: {err}"),
    };
    node.stdin.take().unwrap().write_all(wasm).unwrap();
    let output = node.wait_with_output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

fn module(functions: Vec<SsaFunction>) -> SsaModule {
    SsaModule { name: "wasm".into(), functions, descriptors: Vec::new(), entry_func: None, init_func: None }
}

fn function(id: u32, name: &str, params: &[Type], ret_ty: Type, blocks: Vec<BasicBlock>) -> SsaFunction {
    let next_value = blocks.iter().flat_map(|b| {
        b.params.iter().map(|p| p.0.0).chain(b.insts.iter().map(|i| i.result.0))
    }).max().map_or(params.len() as u32, |v| v + 1);
    SsaFunction {
        id: FuncId(id), binding_id: BindingId(id), name: name.into(), ret_ty, blocks, next_value,
        params: params.iter().cloned().enumerate().map(|(i, ty)| (ValueId(i as u32), ty)).collect(),
        param_names: (0..params.len()).map(|i| format!("p{i}")).collect(),
        effects: EffectSet::PURE, entry_conv: EntryConvention::TypedNative, is_exported: true,
        is_closure_fn: false, optional_payload_params: Vec::new(), vectorizable_loops: Vec::new(), vector_idioms: Vec::new(),
    }
}

fn block(id: u32, params: &[(u32, Type)], insts: Vec<SsaInst>, term: Terminator) -> BasicBlock {
    BasicBlock {
        id: BlockId(id), params: params.iter().cloned().map(|(v, t)| (ValueId(v), t)).collect(), insts, term,
    }
}

fn values(values: &[u32]) -> Vec<ValueId> {
    values.iter().copied().map(ValueId).collect()
}

fn inst(id: u32, ty: Type, op: InstOp, effect: EffectSet) -> SsaInst {
    SsaInst { result: ValueId(id), ty, op, effect, origin: OriginId::DUMMY }
}

fn intrinsic(id: u32, ty: Type, op: Intrinsic, args: &[u32]) -> SsaInst {
    inst(id, ty, InstOp::Intrinsic { op, args: values(args) }, op.effect())
}

fn constant(id: u32, value: i64) -> SsaInst {
    inst(id, I64, InstOp::Const(SsaConst::Int(value, IntWidth::I64)), EffectSet::PURE)
}

fn usize_const(id: u32, value: u64) -> SsaInst {
    inst(id, USIZE, InstOp::Const(SsaConst::UInt(value, IntWidth::USize)), EffectSet::PURE)
}

fn jump(target: u32, args: &[u32]) -> Terminator {
    Terminator::Jump { target: BlockId(target), args: values(args) }
}

fn branch(cond: u32, yes: u32, yes_args: &[u32], no: u32, no_args: &[u32]) -> Terminator {
    Terminator::Branch {
        cond: ValueId(cond), then_bb: BlockId(yes), then_args: values(yes_args),
        else_bb: BlockId(no), else_args: values(no_args),
    }
}

fn ret(id: u32) -> Terminator {
    Terminator::Return(ValueId(id))
}

fn tail(func: u32, args: &[u32]) -> Terminator {
    Terminator::TailCallDirect { func: FuncId(func), args: values(args), origin: OriginId::DUMMY }
}

#[test]
fn executes_nested_loops_and_parallel_branch_transfers() {
    use Intrinsic::*;
    let nested = function(0, "nested", &[I64, I64, I64, BOOL], I64, vec![
        block(0, &[], vec![constant(4, 0), constant(5, 1), constant(6, 3)], jump(1, &[0, 1, 2])),
        block(1, &[(7, I64), (8, I64), (9, I64)], vec![intrinsic(10, BOOL, Eq, &[7, 4])],
            branch(10, 5, &[], 2, &[6, 8, 9])),
        block(2, &[(11, I64), (12, I64), (13, I64)], vec![intrinsic(14, BOOL, Eq, &[11, 4])],
            branch(14, 4, &[], 3, &[])),
        block(3, &[], vec![intrinsic(15, I64, IntSub, &[11, 5])],
            branch(3, 2, &[15, 13, 12], 2, &[15, 12, 13])),
        block(4, &[], vec![intrinsic(16, I64, IntSub, &[7, 5])], jump(1, &[16, 12, 13])),
        block(5, &[], vec![], ret(8)),
    ]);
    let choice = function(1, "choice", &[BOOL, U32, I64, I64], I64, vec![
        block(0, &[], vec![], branch(0, 1, &[2], 1, &[3])),
        block(1, &[(4, I64)], vec![], Terminator::Switch {
            scrutinee: ValueId(1),
            cases: vec![(7, BlockId(3), values(&[4])), (u32::MAX, BlockId(2), vec![])],
            default: (BlockId(4), vec![]),
        }),
        block(2, &[], vec![], jump(3, &[3])),
        block(3, &[(5, I64)], vec![], ret(5)),
        block(4, &[], vec![], jump(3, &[2])),
    ]);
    engine_check(&module(vec![nested, choice]), r#"
        assert.equal(f.nested(0n, 11n, 22n, 1), 11n);
        assert.equal(f.nested(7n, 11n, 22n, 1), 22n);
        assert.equal(f.nested(8n, 11n, 22n, 1), 11n);
        assert.equal(f.nested(7n, 11n, 22n, 0), 11n);
        assert.equal(f.choice(-5, 7, 11n, 22n), 11n);
        assert.equal(f.choice(0, 7, 11n, 22n), 22n);
        assert.equal(f.choice(1, -1, 11n, 22n), 22n);
        assert.equal(f.choice(0, 8, 11n, 22n), 11n);
    "#);
}

#[test]
fn executes_cross_function_tail_calls_with_distinct_signatures() {
    use Intrinsic::*;
    let mut even = function(91, "even", &[I64, I64], I64, vec![
        block(0, &[], vec![inst(2, UNIT, InstOp::Const(SsaConst::Unit), EffectSet::PURE)], tail(17, &[2, 0, 1, 0])),
    ]);
    let mut odd = function(17, "odd", &[UNIT, I64, I64, I64], I64, vec![
        block(0, &[], vec![constant(4, 0), intrinsic(5, BOOL, Eq, &[1, 4])], branch(5, 1, &[], 2, &[])),
        block(1, &[], vec![], ret(2)),
        block(2, &[], vec![constant(6, 1), intrinsic(7, I64, IntSub, &[1, 6]), intrinsic(8, I64, IntAdd, &[2, 3])],
            tail(91, &[7, 8])),
    ]);
    even.is_exported = false;
    odd.is_exported = false;
    let entry = function(88, "entry", &[I64, I64], I64, vec![
        block(0, &[], vec![
            inst(2, I64, InstOp::CallDirect { func: FuncId(91), args: values(&[0, 1]) }, EffectSet::PURE),
            constant(3, 1), intrinsic(4, I64, IntAdd, &[2, 3]),
        ], ret(4)),
    ]);
    let mut dead = scalar(0, "unused_runtime", &[], U64, ClockMonotonicNs);
    dead.is_exported = false;
    let mut never = function(92, "never", &[I64], Type::Never, vec![
        block(0, &[], vec![constant(1, 0), intrinsic(2, BOOL, Eq, &[0, 1])], branch(2, 1, &[], 2, &[])),
        block(1, &[], vec![], Terminator::Unreachable),
        block(2, &[], vec![constant(3, 1), intrinsic(4, I64, IntSub, &[0, 3])], tail(92, &[4])),
    ]);
    never.is_exported = false;
    let to_never_i64 = function(93, "to_never_i64", &[I64], I64,
        vec![block(0, &[], vec![], tail(92, &[0]))]);
    let to_never_f32 = function(94, "to_never_f32", &[I64], F32,
        vec![block(0, &[], vec![], tail(92, &[0]))]);
    let mut m = module(vec![even, dead, odd, entry, never, to_never_i64, to_never_f32]);
    m.entry_func = Some(FuncId(88));
    engine_check(&m, r#"
        assert.equal(f.main(200000n, 6n), 20000100007n);
        assert.equal(f.main(1n, 15n), 17n);
        assert.equal(f.main(0n, -6n), -5n);
        assert.throws(() => f.to_never_i64(100000n), /unreachable/);
        assert.throws(() => f.to_never_f32(2n), /unreachable/);
    "#);
}

fn scalar(id: u32, name: &str, args: &[Type], result: Type, op: Intrinsic) -> SsaFunction {
    let n = args.len() as u32;
    let operands: Vec<_> = (0..n).collect();
    let body = vec![block(0, &[], vec![intrinsic(n, result.clone(), op, &operands)], ret(n))];
    function(id, name, args, result, body)
}

#[test]
fn constant_shift_guards_follow_width_not_effect_annotations() {
    let shift = |id, name, count| function(id, name, &[U8], U8, vec![
        block(0, &[], vec![
            inst(1, U32, InstOp::Const(SsaConst::UInt(count, IntWidth::U32)), EffectSet::PURE),
            inst(2, U8, InstOp::Intrinsic { op: Intrinsic::Shr, args: values(&[0, 1]) }, EffectSet::PURE),
        ], jump(1, &[2])),
        block(1, &[(3, U8)], vec![], ret(3)),
    ]);
    let m = module(vec![shift(0, "high", 7), shift(1, "invalid", 8), shift(2, "wide", 256)]);
    let llvm = flisp_codegen::emit_llvm_ir(&m, flisp_common::TargetTriple::Wasm32);
    assert_eq!(llvm.matches("phi i8 [ %v2, %bb0 ]").count(), 1, "{llvm}");
    assert_eq!(llvm.matches("phi i8 [ %v2, %sh_ok_2 ]").count(), 2, "{llvm}");
    assert_eq!(llvm.matches("sh_trap_2:").count(), 2, "{llvm}");
    engine_check(&m, r#"
        assert.equal(f.high(255), 1);
        raises(() => f.invalid(255));
        raises(() => f.wide(255));
    "#);
}

#[test]
fn preserves_scalar_widths_ieee_values_and_arithmetic_failures() {
    use Intrinsic::*;
    let rows = [
        ("add8", &[I8, I8][..], I8, IntAdd), ("neg8", &[U8], U8, IntNeg),
        ("div8", &[I8, I8], I8, IntDiv), ("rem64", &[I64, I64], I64, IntRem),
        ("divU64", &[U64, U64], U64, IntDiv), ("shl8", &[U8, U32], U8, Shl),
        ("shr64", &[I64, U32], I64, Shr), ("rot8", &[I8, U32], I8, Rotl),
        ("clz8", &[I8], U32, Clz), ("ctz8", &[U8], U32, Ctz), ("pop8", &[I8], U32, Popcnt),
        ("satAdd8", &[I8, I8], I8, SaturatingAdd), ("satSub64", &[I64, I64], I64, SaturatingSub),
        ("satMul64", &[I64, I64], I64, SaturatingMul), ("satUMul64", &[U64, U64], U64, SaturatingMul),
        ("ltU64", &[U64, U64], BOOL, Lt), ("ltI8", &[I8, I8], BOOL, Lt),
        ("eqF64", &[F64, F64], BOOL, Eq), ("addF32", &[F32, F32], F32, FAdd),
        ("fmin", &[F64, F64], F64, FMin), ("fmax", &[F64, F64], F64, FMax),
        ("floatToInt", &[F64], I8, FloatToInt), ("intToFloat", &[U64], F64, IntToFloat),
        ("widenI8", &[I8], I64, IntCast), ("widenU32", &[U32], U64, IntCast),
        ("f32Bits", &[F32], U32, BitcastF32ToU32), ("bitsF32", &[U32], F32, BitcastU32ToF32),
        ("u32Char", &[U32], Type::Char, U32ToChar), ("charU32", &[Type::Char], U32, CharToU32),
    ];
    let funcs = rows.into_iter().enumerate().map(|(i, (name, args, ret, op))| scalar(i as u32, name, args, ret, op)).collect();
    engine_check(&module(funcs), r#"
        assert.equal(f.add8(127, 1), -128);
        assert.equal(f.neg8(254), 2);
        assert.equal(f.div8(-7, 2), -3);
        assert.throws(() => f.div8(-128, -1), WebAssembly.Exception);
        assert.throws(() => f.div8(5, 0), WebAssembly.Exception);
        assert.equal(f.rem64(-7n, 2n), -1n);
        assert.throws(() => f.rem64(-(1n << 63n), -1n), WebAssembly.Exception);
        assert.equal(f.divU64(-1n, 2n), (1n << 63n) - 1n);
        assert.throws(() => f.divU64(1n, 0n), WebAssembly.Exception);
        assert.equal(f.shl8(129, 1), 2);
        raises(() => f.shl8(1, 8));
        raises(() => f.shr64(1n, 64));
        raises(() => f.shr64(1n, -1));
        assert.equal(f.shr64(-32n, 2), -8n);
        assert.equal(f.rot8(-127, 9), 3);
        assert.equal(f.rot8(-127, 0), -127);
        assert.equal(f.clz8(0), 8);
        assert.equal(f.clz8(-3), 0);
        assert.equal(f.ctz8(0), 8);
        assert.equal(f.pop8(-2), 7);
        assert.equal(f.satAdd8(127, 1), 127);
        assert.equal(f.satAdd8(-128, -1), -128);
        assert.equal(f.satAdd8(-100, 12), -88);
        const min = -(1n << 63n), max = -min - 1n;
        assert.equal(f.satSub64(max, -2n), max);
        assert.equal(f.satSub64(min, 2n), min);
        assert.equal(f.satSub64(13n, -2n), 15n);
        assert.equal(f.satMul64(min, -1n), max);
        assert.equal(f.satMul64(-1n, min), max);
        assert.equal(f.satMul64(min, 2n), min);
        assert.equal(f.satMul64(min, 0n), 0n);
        assert.equal(f.satMul64(-6n, -9n), 54n);
        assert.equal(f.satUMul64(-1n, 3n), -1n);
        assert.equal(f.satUMul64(-1n, 0n), 0n);
        assert.equal(f.ltU64(-1n, 0n), 0);
        assert.equal(f.ltI8(255, 0), 1);
        assert.equal(f.eqF64(NaN, NaN), 0);
        assert.equal(f.eqF64(-0, 0), 1);
        assert.equal(f.addF32(16777216, 1), 16777216);
        assert.equal(f.fmin(NaN, 5), 5);
        assert.equal(f.fmin(5, NaN), 5);
        assert.equal(f.fmin(0, -0), -0);
        assert.equal(f.fmax(-0, 0), 0);
        assert.equal(f.floatToInt(NaN), 0);
        assert.equal(f.floatToInt(Infinity), 127);
        assert.equal(f.floatToInt(-Infinity), -128);
        assert.equal(f.floatToInt(-1.75), -1);
        assert.equal(f.intToFloat(-1n), 2 ** 64);
        assert.equal(f.widenI8(255), -1n);
        assert.equal(f.widenU32(-1), 4294967295n);
        assert.equal(f.f32Bits(-0), -2147483648);
        assert.equal(f.bitsF32(-2147483648), -0);
        assert.equal(f.u32Char(0x10ffff), 0x10ffff);
        assert.equal(f.charU32(0xe000), 0xe000);
        raises(() => f.u32Char(0xd800));
        raises(() => f.u32Char(0xdfff));
        raises(() => f.u32Char(0x110000));
    "#);
}

fn compile_source(src: &str) -> Vec<u8> {
    compile_source_at(src, true)
}

fn compile_source_at(src: &str, optimized: bool) -> Vec<u8> {
    let mut sources = SourceMap::new();
    let mut symbols = SymbolInterner::new();
    let mut origins = OriginTable::new();
    let mut diagnostics = DiagnosticBag::new();
    let expanded = load_and_expand_graph(
        "wasm", None, src, &[], ExpandConfig::default(), &mut sources, &mut symbols,
        &mut origins, &mut diagnostics,
    );
    let mut typed = TypeChecker::new().check_module(&expanded.module, &symbols, &mut diagnostics).module;
    monomorphize_module(&mut typed, &mut symbols, &mut diagnostics);
    assert!(!diagnostics.has_errors(), "{}", diagnostics.render_all(&sources, Some(&origins), Some(&symbols)));
    if optimized { partial_eval_module(&mut typed, &mut symbols, 64); }
    let mut ssa = lower_to_ssa(&typed, &symbols);
    if optimized { optimize_ssa_module(&mut ssa, &OptConfig::default()); }
    emit_wasm(&ssa, &typed.type_defs, &symbols, None).unwrap()
}

#[test]
fn known_calls_with_captures_and_first_class_fallbacks() {
    for optimized in [false, true] {
        let code = compile_source_at(r#"
            (defn offset ((x I64)) I64 (+ x 3))
            (defn apply ((f (Fn (I64) I64)) (x I64)) I64 (f x))
            (defn main ((x I64)) I64
              (let ((a (cell x)) (named offset))
                (let ((direct (fn ((v I64)) I64 (+ v (cell-get a))))
                      (escaped (fn ((v I64)) I64 (- v x))))
                  (cell-set! a 7)
                  (+ (direct (direct x)) (+ (apply escaped 20) (named x))))))
        "#, optimized);
        engine_check_bytes(&code, "assert.equal(f.main(5n), 42n); assert.equal(f.main(-37n), 0n);");
    }
}

#[test]
fn compiles_source_and_runs_scalar_module_initialization() {
    let wasm = compile_source(r#"
        (def scale (f/ 9.0 2.0))
        (defn main ((x I64)) I64
          (+ (float->int scale) x))
    "#);
    engine_check_bytes(&wasm, r#"
        assert.equal(f.main(7n), 11n);
        assert.equal(f.main(-10n), -6n);
    "#);
}

#[test]
fn executes_fixed_array_source_with_packed_and_nested_elements() {
    let wasm = compile_source(r#"
        (def stored (make-array (Array I16 3) -12345))
        (defn update ((a (Array I16 3)) (i USize)) (Array I16 3)
          (array-set! a i -32768)
          a)

        (defn main ((i USize)) Bool
          (let* ((outer (make-array (Array (Array I16 3) 2) stored))
                 (signed (make-array (Array I8 2) -128))
                 (bytes (make-array (Array U8 2) 255))
                 (shorts (make-array (Array U16 3) 65535))
                 (floats (make-array (Array F32 1) -3.5f32))
                 (doubles (make-array (Array F64 1) -0.25))
                 (words (make-array (Array I64 1) 4294967296))
                 (empty (make-array (Array U8 0) 0))
                 (alias (update (array-ref outer 0) i)))
            (array-set! outer 0 (make-array (Array I16 3) 10))
            (array-set! signed i -127)
            (array-set! bytes i 250)
            (array-set! shorts i 65534)
            (and (= (array-ref signed 0) -128)
                 (= (array-ref signed 1) -127)
                 (= (array-ref bytes 0) 255)
                 (= (array-ref bytes 1) 250)
                 (= (array-ref shorts 1) 65534)
                 (= (array-ref shorts 2) 65535)
                 (= (bitcast-f32-u32 (array-ref floats 0)) 3227516928u32)
                 (= (array-ref doubles 0) -0.25)
                 (= (array-ref words 0) 4294967296)
                 (= (array-ref stored i) -32768)
                 (= (array-ref alias 0) -12345)
                 (= (array-ref (array-ref outer 0) i) 10)
                 (= (array-ref (array-ref outer 1) i) -32768)
                 (= (array-length empty) 0)
                 (= (array-length outer) 2))))
    "#);
    engine_check_bytes(&wasm, r#"
        assert.equal(f.main(1n), 1);
        raises(() => f.main(3n));
        raises(() => f.main(0x1_0000_0001n));
        raises(() => f.main(-1n));
    "#);
}

#[test]
fn wasm_dynamic_buffers_check_untruncated_indices_and_freeze_without_aliasing() {
    let wasm = compile_source(r#"
        (export main probe empty)
        (defn probe ((n USize) (i USize)) U8
          (buffer-ref (make-buffer n 91u8) i))
        (defn empty () USize
          (frozen-length (freeze-buffer (the (Buffer U8) (make-zeroed-buffer 0)))))
        (defn main ((n USize)) Bool
          (let* ((words (make-buffer n -513i16))
                 (snapshot (freeze-buffer words))
                 (refs (the (Buffer (Cell I64)) (make-zeroed-buffer n)))
                 (shared (cell 7)))
            (buffer-set! refs 0 shared)
            (buffer-clear! refs 1)
            (buffer-set! refs 1 (cell 11))
            (cell-set! (buffer-ref refs 0) 42)
            (buffer-set! words 0 23)
            (buffer-clear! words 1)
            (and (= (buffer-length words) n) (= (frozen-length snapshot) n)
                 (= (buffer-ref words 0) 23) (= (buffer-ref words 1) 0)
                 (= (frozen-ref snapshot 0) -513) (= (frozen-ref snapshot 1) -513)
                 (= (cell-get shared) 42) (= (cell-get (buffer-ref refs 1)) 11))))
    "#);
    engine_check_bytes(&wasm, r#"
        assert.equal(f.main(3n), 1);
        assert.equal(f.empty(), 0n);
        assert.equal(f.probe(2n, 1n), 91);
        raises(() => f.probe(2n, 2n));
        raises(() => f.probe(2n, 0x1_0000_0001n));
        raises(() => f.probe(2n, -1n));
        traps(() => f.probe(0x1_0000_0002n, 1n));
        traps(() => f.probe(-1n, 1n));
    "#);
}

#[test]
fn wasm_nested_views_alias_owner_preserve_subrange_bounds_and_handle_empty_windows() {
    let wasm = compile_source(r#"
        (export main read-window window-length)
        (defn read-window ((start USize) (end USize) (i USize)) U8
          (let ((b (make-buffer 5 11u8)))
            (ref (subslice (buffer->read-slice b) start end) i)))
        (defn window-length ((start USize) (end USize)) USize
          (length (subslice (buffer->slice (make-buffer 5 11u8)) start end)))
        (defn sum ((xs (ReadSlice I64))) I64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 0i64))
              (if (< i n) (recur (+ i 1) (+ acc (ref xs i))) acc))))
        (defn replace ((xs (Slice I64)) (value I64)) Unit
          (let ((n (length xs)))
            (loop ((i 0usize))
              (if (< i n) (begin (set! xs i value) (recur (+ i 1))) ()))))
        (defn main ((n USize)) Bool
          (let* ((b (make-buffer n -1i64))
                 (outer (subslice (buffer->slice b) 1 5))
                 (inner (subslice outer 1 3))
                 (live (buffer->read-slice inner))
                 (frozen (frozen->read-slice (freeze-buffer b))))
            (set! inner 0 43)
            (buffer-set! b 3 19)
            (replace (subslice inner 1 2) 20)
            (replace (subslice inner 2 2) 90)
            (and (= (buffer-ref b 2) 43) (= (ref outer 2) 20)
                 (= (buffer-ref b 1) -1) (= (buffer-ref b 4) -1)
                 (= (length live) 2) (= (sum live) 63)
                 (= (sum (subslice live 2 2)) 0)
                 (= (ref frozen 2) -1) (= (ref frozen 3) -1))))
    "#);
    engine_check_bytes(&wasm, r#"
        assert.equal(f.main(6n), 1);
        const read = f['read-window'], length = f['window-length'];
        assert.equal(read(1n, 3n, 1n), 11);
        assert.equal(length(5n, 5n), 0n);
        raises(() => read(1n, 3n, 2n)); // in owner, but not in the view
        raises(() => read(1n, 3n, 0x1_0000_0001n));
        raises(() => read(2n, 2n, 0n));
        raises(() => length(3n, 2n));
        raises(() => length(0n, 6n));
        raises(() => length(0n, 0x1_0000_0001n));
        raises(() => length(-1n, 1n));
    "#);
}

#[test]
fn wasm_cells_preserve_reference_identity_packed_mutation_and_unit_fields() {
    let wasm = compile_source(r#"
        (def shared (cell (cell 127i8)))
        (def untouched (cell ()))
        (defn replace ((c (Cell (Cell I8))) (next (Cell I8))) (Cell I8)
          (let ((previous (cell-get c)))
            (cell-set! c next)
            previous))
        (defn main ((x I8)) I64
          (let* ((before (cell-get shared))
                 (saved (replace shared (cell x))))
            (cell-set! untouched ())
            (cell-get untouched)
            (cell-set! saved (+ (cell-get saved) 1i8))
            (+ (* 256 (as-i64 (cell-get before))) (as-i64 (cell-get (cell-get shared))))))
    "#);
    engine_check_bytes(&wasm, r#"
        assert.equal(f.main(-1), -32769n);
        assert.equal(f.main(42), 42n);
    "#);
}

#[test]
fn inactive_sum_lanes_cross_edges_but_consuming_a_null_reference_traps() {
    let cell = Type::Cell(Box::new(I64));
    let pick = function(0, "pick", &[BOOL], I64, vec![
        block(0, &[], vec![
            constant(1, 42),
            intrinsic(2, cell.clone(), Intrinsic::CellNew, &[1]),
            inst(3, cell.clone(), InstOp::Const(SsaConst::NullRef), EffectSet::PURE),
        ], jump(1, &[3])),
        block(1, &[(4, cell.clone())], vec![
            inst(5, cell.clone(), InstOp::Copy(ValueId(4)), EffectSet::PURE),
            inst(6, cell, InstOp::Select {
                cond: ValueId(0), then_val: ValueId(2), else_val: ValueId(5),
            }, EffectSet::PURE),
            intrinsic(7, I64, Intrinsic::CellGet, &[6]),
        ], ret(7)),
    ]);
    engine_check(&module(vec![pick]), "assert.equal(f.pick(1), 42n); traps(() => f.pick(0));");
}

#[test]
fn invariant_optional_buffer_is_only_read_under_its_tag() {
    let wasm = compile_source(r#"
        (data Packet Empty (Full (Buffer I64)))
        (defn main ((present Bool) (n I64)) I64
          (let ((p (if present (Full (make-buffer 7usize 42i64)) Empty)))
            (loop ((i n) (total 0i64))
              (if (= i 0) total
                  (recur (- i 1) (+ total (match p
                    (Empty 1)
                    ((Full b) (as-i64 (buffer-length b))))))))))
    "#);
    engine_check_bytes(&wasm, r#"
        assert.equal(f.main(0, 3n), 3n);
        assert.equal(f.main(1, 3n), 21n);
        assert.equal(f.main(0, 0n), 0n);
    "#);
}

#[test]
fn executes_mutable_records_and_recursive_typed_matches() {
    let wasm = compile_source(r#"
        (export main singleton score)
        (record Node (mut unused Unit) (mut next Tree) (edges (Buffer Tree)) (mut weight I8) (count U16))
        (data Tree Empty (Fork Node) (Delta I8) (Unsigned U16) (Marked Unit U64))
        (data (Chain T) Fin (Keep T (Chain T)))
        (defn singleton ((n I8)) Tree (Delta n))

        (defn score ((tree Tree)) I64
          (match tree
            (Empty 0)
            ((Delta n) (as-i64 n))
            ((Unsigned n) (as-i64 n))
            ((Marked _ n) (as-i64 n))
            ((Fork (Node (next (Delta n)))) (+ 4 (as-i64 n)))
            ((Fork n) (as-i64 (Node-weight n)))))

        (defn last-score ((chain (Chain Tree))) I64
          (match chain
            (Fin 0)
            ((Keep tree Fin) (score tree))
            ((Keep _ tail) (last-score tail))))

        (defn main ((x I8)) I64
          (let* ((edges (make-buffer 1 Empty))
                 (node (make-Node () (Delta x) edges 0i8 65535u16))
                 (root (Fork node))
                 (before (score root)))
            (set-Node-unused! node ())
            (set-Node-next! node root)
            (match (Node-next node)
              ((Fork alias)
                (begin
                  (set-Node-weight! alias x)
                  (buffer-set! (Node-edges alias) 0 (Delta (Node-weight alias)))))
              (_ ()))
            (+ before
               (+ (last-score (Keep Empty (Keep (buffer-ref edges 0) Fin)))
                  (+ (score (Unsigned (Node-count node)))
                     (score (Marked () 4294967296u64)))))))
    "#);
    engine_check_bytes(&wasm, r#"
        const tree = f.singleton(-123);
        assert.equal(typeof tree, 'object');
        assert.equal(f.score(tree), -123n);
        assert.equal(f.main(-128), 4295032579n);
        assert.equal(f.main(127), 4295033089n);
        assert.equal(f.main(-1), 4295032833n);
    "#);
}

#[test]
fn wasm_integer_strings_cover_every_decimal_threshold_and_both_signs() {
    let source = r#"
        (export ufmt ifmt size byte)
        (defn ufmt ((n U64)) String (u64->string n))
        (defn ifmt ((n I64)) String (i64->string n))
        (defn size ((s String)) USize (string-byte-len s))
        (defn byte ((s String) (i USize)) U8 (string-byte-at s i))
    "#;
    for optimized in [false, true] {
        engine_check_bytes(&compile_source_at(source, optimized), r#"
            const asText = s => Array.from({ length: Number(f.size(s)) },
                (_, i) => String.fromCharCode(f.byte(s, BigInt(i)))).join('');
            for (let t = 1n; t <= 10000000000000000000n; t *= 10n) {
                for (const x of [t - 1n, t, t + 1n]) {
                    assert.equal(asText(f.ufmt(x)), String(x));
                    if (x < (1n << 63n)) {
                        assert.equal(asText(f.ifmt(x)), String(x));
                        assert.equal(asText(f.ifmt(-x)), String(-x));
                    }
                }
            }
            assert.equal(asText(f.ufmt(-1n)), '18446744073709551615');
            assert.equal(asText(f.ifmt(-(1n << 63n))), '-9223372036854775808');
            assert.equal(asText(f.ifmt((1n << 63n) - 1n)), '9223372036854775807');
        "#);
    }
}

#[test]
fn checked_wasm_scalars_reach_typed_handlers_with_hosted_payloads() {
    let source = r#"
        (export shift scalar)
        (defn shift ((n U32)) String
          (try (u64->string (shl 1u64 n)) (catch (error String) error)))
        (defn scalar ((x U32)) String
          (try (u64->string (as-u64 (char->u32 (u32->char x)))) (catch (error String) error)))
        (defn main () Bool
          (and (string=? (shift 63u32) "9223372036854775808")
               (string=? (shift 64u32) "ArithmeticError: shift count 64 out of range")
               (string=? (shift 4294967295u32) "ArithmeticError: shift count 4294967295 out of range")
               (string=? (scalar 55295u32) "55295")
               (string=? (scalar 57344u32) "57344")
               (string=? (scalar 55296u32) "ArithmeticError: invalid Unicode scalar")
               (string=? (scalar 1114112u32) "ArithmeticError: invalid Unicode scalar")))
    "#;
    for optimized in [false, true] {
        engine_check_bytes(&compile_source_at(source, optimized), "assert.equal(f.main(), 1);");
    }
}

#[test]
fn preserves_array_identity_through_typed_select_block_parameters_and_calls() {
    let array = Type::Array { elem: Box::new(I32), len: 2 };
    let make = function(0, "make", &[I32], array.clone(), vec![
        block(0, &[], vec![
            usize_const(1, 2),
            intrinsic(2, array.clone(), Intrinsic::BufNew, &[1, 0]),
        ], ret(2)),
    ]);
    let choose = function(1, "choose", &[BOOL, array.clone(), array.clone(), USIZE, I32], array.clone(), vec![
        block(0, &[], vec![
            inst(5, array.clone(), InstOp::Select {
                cond: ValueId(0), then_val: ValueId(1), else_val: ValueId(2),
            }, EffectSet::PURE),
        ], jump(1, &[5])),
        block(1, &[(6, array.clone())], vec![], tail(2, &[6, 3, 4])),
    ]);
    let mut write = function(2, "write", &[array.clone(), USIZE, I32], array.clone(), vec![
        block(0, &[], vec![
            inst(3, USIZE, InstOp::SliceDataPtr { slice: ValueId(0), elem_stride: 4 }, EffectSet::PURE),
            inst(4, I32, InstOp::UncheckedLoad {
                base_ptr: ValueId(3), index: ValueId(1), elem_stride: 4, elem_ty: I32,
            }, EffectSet::READ),
            intrinsic(5, I32, Intrinsic::IntAdd, &[4, 2]),
            inst(6, UNIT, InstOp::UncheckedStore {
                base_ptr: ValueId(3), index: ValueId(1), value: ValueId(5), elem_stride: 4, elem_ty: I32,
            }, EffectSet::WRITE),
        ], ret(0)),
    ]);
    write.is_exported = false;
    let read = function(3, "read", &[array.clone(), USIZE], I32, vec![
        block(0, &[], vec![
            inst(2, I32, InstOp::CheckedLoad { slice: ValueId(0), index: ValueId(1), elem_ty: I32 },
                EffectSet::READ.union(EffectSet::RAISE)),
        ], ret(2)),
    ]);
    let length = function(4, "length", &[array], USIZE, vec![
        block(0, &[], vec![inst(1, USIZE, InstOp::SliceLen(ValueId(0)), EffectSet::PURE)], ret(1)),
    ]);
    engine_check(&module(vec![make, choose, write, read, length]), r#"
        const a = f.make(10), b = f.make(20);
        assert.equal(f.length(a), 2n);
        const alias = f.choose(1, a, b, 1n, 35);
        assert.equal(f.read(alias, 1n), 45);
        assert.equal(f.read(a, 1n), 45);
        assert.equal(f.read(a, 0n), 10);
        assert.equal(f.read(b, 1n), 20);
        assert.equal(f.read(f.choose(0, a, b, 0n, 40), 0n), 60);
        assert.equal(f.read(b, 0n), 60);
        raises(() => f.read(a, 2n));
        raises(() => f.read(a, 0x1_0000_0000n));
    "#);
}

#[test]
fn wasm_closures_capture_typed_views_records_and_mutable_state() {
    let source = r#"
        (record Payload (mut offset I8) (view (ReadSlice I16)))
        (record Callback (run (Fn (Unit I64) I64)))
        (defn double ((u Unit) (x I64)) I64 (* x 2))
        (defn choose ((mutate Bool) (p Payload) (initial I64) (taken Unit)) (Fn (Unit I64) I64)
          (if mutate
              (let ((view (Payload-view p)) (state (cell initial)) (delta -8i8))
                (fn ((u Unit) (x I64)) I64
                  (let ((old (cell-get state)) (weight (Payload-offset p)))
                    (cell-set! state (+ old x))
                    (set-Payload-offset! p (+ weight 1i8))
                    (+ (+ old (double taken (as-i64 weight)))
                       (+ (as-i64 delta) (as-i64 (ref view 0)))))))
              double))
        (defn main ((mutate Bool) (initial I64)) I64
          (let* ((owner (make-buffer 4 0i16))
                 (view (subslice (buffer->read-slice owner) 2 3))
                 (payload (make-Payload -2i8 view))
                 (cb (make-Callback (choose mutate payload initial ()))))
            (buffer-set! owner 2 -7i16)
            ((Callback-run cb) () 3)
            (+ ((Callback-run cb) () 5) (as-i64 (Payload-offset payload)))))
    "#;
    for optimized in [false, true] {
        engine_check_bytes(&compile_source_at(source, optimized), r#"
            assert.equal(f.main(false, 52n), 8n);
            assert.equal(f.main(true, 52n), 38n);
            assert.equal(f.main(true, 53n), 39n);
        "#);
    }
}

#[test]
fn wasm_closures_tail_transfer_between_distinct_signatures() {
    let source = r#"
        (defn main ((n I64) (base I64)) I64
          (letrec ((even (fn ((k I64)) I64
                           (if (= k 0) base (odd false (- k 1)))))
                   (odd (fn ((flag Bool) (k I64)) I64
                          (if (= k 0) (+ base (if flag 3 step)) (even (- k 1)))))
                   (step 1i64))
            (even n)))
    "#;
    for optimized in [false, true] {
        engine_check_bytes(&compile_source_at(source, optimized), r#"
            assert.equal(f.main(100000n, 41n), 41n);
            assert.equal(f.main(100001n, 41n), 42n);
        "#);
    }
}

#[test]
fn wasm_closures_tail_transfer_to_a_never_returning_division_failure() {
    let source = r#"
        (defn main ((n I64)) I64
          (letrec ((one (fn ((k I64)) Never
                          (if (= k 0) (two (/ 1 k)) (two (- k 1)))))
                   (two (fn ((k I64)) Never (one k))))
            (one n)))
    "#;
    for optimized in [false, true] {
        engine_check_bytes(&compile_source_at(source, optimized), r#"
            assert.throws(() => f.main(100000n), WebAssembly.Exception);
        "#);
    }
}

#[test]
fn wasm_closures_follow_the_elaborated_lambda_list_and_evaluation_order() {
    let source = r#"
        (deftype Callable () (Fn (I64 &optional I64 &rest I64 &key (:first I64) (:second I64)) I64))
        (defn target ((x I64) &optional (y I64 10) &rest (tail I64)
                       &key (first I64 20) (second I64 30)) I64
          (+ (+ x y) (+ (as-i64 (buffer-length tail)) (+ (* first 10) second))))
        (defn invoke ((f Callable) (trace (Cell I64))) I64
          (let ((mark (fn ((x I64)) I64
                        (cell-set! trace (+ (* 10 (cell-get trace)) x)) x)))
            ((begin (mark 1) f) (mark 2) (mark 3) (mark 4) :second (mark 5) :first (mark 6))))
        (defn defaults ((f Callable) (x I64)) I64 (f x))
        (defn main ((x I64)) I64
          (let* ((trace (cell 0))
                 (answer (invoke target trace)))
            (if (= (cell-get trace) 123456) (+ answer (defaults target x)) 0)))
    "#;
    for optimized in [false, true] {
        engine_check_bytes(&compile_source_at(source, optimized), "assert.equal(f.main(5n), 316n);");
    }
}

#[test]
fn rejects_runtime_instructions_and_irreducible_flow() {
    let bad = scalar(0, "host", &[], U64, Intrinsic::TcpListen);
    let err = emit_wasm(&module(vec![bad]), &[], &SymbolInterner::new(), None).unwrap_err();
    assert!(err.contains("function 'host': bb0 value %0: unsupported intrinsic TcpListen"), "{err}");

    let f = function(0, "multiple_entry", &[BOOL], I32, vec![
        block(0, &[], vec![], branch(0, 1, &[], 2, &[])),
        block(1, &[], vec![], jump(2, &[])),
        block(2, &[], vec![], jump(1, &[])),
    ]);
    let err = emit_wasm(&module(vec![f]), &[], &SymbolInterner::new(), None).unwrap_err();
    assert!(err.contains("irreducible CFG: backedge"), "{err}");
}

#[test]
fn wasm_supports_extended_strings_scratch_identity_and_slice_bulk_ops() {
    let source = r#"
        (defn main () Bool
          (let* ((a (make-buffer 4 0u8))
                 (b (make-buffer 4 0u8))
                 (sa (buffer->slice a))
                 (sb (buffer->slice b)))
            (slice-fill! sa 65u8)
            (slice-copy! sb (buffer->read-slice a))
            (let ((decoded (bytes->string sb))
                  (sc (with-scratch (tmp I64 3)
                        (scratch-set! tmp 0 10)
                        (scratch-set! tmp 1 20)
                        (scratch-set! tmp 2 12)
                        (+ (+ (scratch-ref tmp 0) (scratch-ref tmp 1)) (scratch-ref tmp 2)))))
              (and (= sc 42)
                   (string=? decoded "AAAA")
                   (string<? "abc" "abd")
                   (not (string<? "abd" "abc"))
                   (string<? "ab" "abc")
                   (string-starts-with? "flisp-wasm" "flisp")
                   (string-ends-with? "flisp-wasm" "wasm")
                   (not (string-starts-with? "hi" "hello"))
                   (string=? (bool->string true) "true")
                   (string=? (bool->string false) "false")
                   (string=? (char->string (u32->char 65u32)) "A")
                   (string=? (char->string (u32->char 955u32)) "λ")
                   (string=? (char->string (u32->char 129408u32)) "🦀")
                   (string-contains? "hello flisp world" "flisp")
                   (not (string-contains? "hello" "xyz"))
                   (= (string-index-of "hello flisp world" "flisp") 6)
                   (= (string-index-of "hello" "xyz") -1)
                   (string=? (string-trim "  \t flisp \r\n ") "flisp")
                   (= (string->i64 "42") 42)
                   (= (string->i64 "-9223372036854775808") -9223372036854775808)
                   (identical? a a)
                   (not (identical? a b))))))
    "#;
    for optimized in [false, true] {
        engine_check_bytes(&compile_source_at(source, optimized), "assert.equal(f.main(), 1);");
    }
}

#[test]
fn wasm_packets_cover_strides_guards_and_reduction_seeds() {
    let wasm = compile_source(r#"
        (export make put window pairs quads dot guarded backward embedded)
        (defn backward ((x (Slice U64)) (seed U64)) U64
          (loop ((i (length x)) (a seed))
            (if (> i 0usize)
                (let ((j (- i 1))) (recur j (bit-and a (bit-or (shl (ref x j) 5u32) 15u64)))) a)))
        (defn embedded ((x (Slice U64)) (seed U64)) U64
          (loop ((j 0u64) (total seed))
            (if (< j 3u64)
                (let ((s (loop ((i 0usize) (a (+ total j)))
                           (if (< i (length x))
                               (recur (+ i 1) (+ a (bit-xor (ref x i) 123u64))) a))))
                  (recur (+ j 1) (* s 7u64)))
                total)))
        (defn make ((n USize)) (Slice U64) (buffer->slice (make-buffer n 0u64)))
        (defn put ((x (Slice U64)) (i USize) (v U64)) Unit (set! x i v))
        (defn window ((x (Slice U64)) (i USize) (j USize)) (Slice U64) (subslice x i j))
        (defn pairs ((x (Slice U64)) (seed U64)) U64
          (loop ((i 0usize) (a seed))
            (if (< (+ i 1) (length x))
                (recur (+ i 2) (+ a (* (ref x i) (shr (ref x (+ i 1)) 7u32)))) a)))
        (defn quads ((x (Slice U64))) U64
          (loop ((i 0usize) (a 83u64))
            (if (< (+ i 3) (length x))
                (recur (+ i 4) (bit-xor a (+ (* (ref x (+ i 3)) (ref x i))
                                            (- (ref x (+ i 1)) (ref x (+ i 2)))))) a)))
        (defn dot ((x (Slice U64)) (y (Slice U64))) U64
          (loop ((i 0usize) (a 3u64))
            (if (< i (length x)) (recur (+ i 1) (+ a (* (ref x i) (ref y i)))) a)))
        (defn guarded ((x (Slice U64)) (y (Slice U64))) U64
          (if (= (length x) (length y))
              (loop ((i 0usize) (a 3u64))
                (if (< i (length x)) (recur (+ i 1) (+ a (* (ref x i) (ref y i)))) a))
              997u64))
    "#);
    assert!(wasm.windows(3).any(|w| w == [0xfd, 0xd5, 1]), "expected i64x2.mul");
    engine_check_bytes(&wasm, r#"
        const data = Array.from({length: 56}, (_, i) => BigInt.asUintN(64, BigInt(i) * 0x9e3779b97f4a7c15n));
        const all = f.make(BigInt(data.length));
        data.forEach((v, i) => f.put(all, BigInt(i), v));
        const word = x => BigInt.asIntN(64, x);
        for (let n = 0; n < 50; ++n) {
            const x = f.window(all, 1n, BigInt(n + 1)), y = f.window(all, 3n, BigInt(n + 3));
            const longer = f.window(all, 3n, BigInt(n + 4));
            let p = -19n, q = 83n, d = 3n;
            for (let i = 1; i <= n; ++i) d += data[i] * data[i + 2];
            for (let i = 1; i + 1 <= n; i += 2) p += data[i] * (data[i + 1] >> 7n);
            for (let i = 1; i + 3 <= n; i += 4) q ^= data[i + 3] * data[i] + data[i + 1] - data[i + 2];
            let mask = -6n, total = -123n, sum = 0n;
            for (let i = 1; i <= n; ++i) {
                mask &= (data[i] << 5n) | 15n;
                sum += data[i] ^ 123n;
            }
            for (let j = 0n; j < 3n; ++j) total = (total + j + sum) * 7n;
            assert.equal(f.backward(x, -6n), word(mask));
            assert.equal(f.embedded(x, -123n), word(total));
            assert.equal(f.pairs(x, -19n), word(p));
            assert.equal(f.quads(x), word(q));
            assert.equal(f.dot(x, longer), word(d));
            assert.equal(f.guarded(x, y), word(d));
            assert.equal(f.guarded(x, longer), 997n);
            raises(() => f.dot(longer, x));
        }
    "#);
}

#[test]
fn wasm_packets_preserve_overlap_order_and_partial_writes() {
    let wasm = compile_source(r#"
        (export make put get window forward backward affine)
        (defn make ((n USize)) (Slice U64) (buffer->slice (make-buffer n 0u64)))
        (defn put ((x (Slice U64)) (i USize) (v U64)) Unit (set! x i v))
        (defn get ((x (Slice U64)) (i USize)) U64 (ref x i))
        (defn window ((x (Slice U64)) (i USize) (j USize)) (Slice U64) (subslice x i j))
        (defn forward ((d (Slice U64)) (s (Slice U64)) (a U64) (b U64)) Unit
          (loop ((i 0usize))
            (if (< i (length s))
                (begin (set! d i (bit-xor (shl (+ (ref s i) a) 3u32) b)) (recur (+ i 1))) ())))
        (defn backward ((d (Slice U64)) (s (Slice U64)) (a U64) (b U64)) Unit
          (loop ((i (length s)))
            (if (> i 0usize)
                (let ((j (- i 1))) (set! d j (bit-xor (shl (+ (ref s j) a) 3u32) b)) (recur j)) ())))
        (defn affine ((d (Slice U64)) (s (Slice U64))) Unit
          (loop ((i 0usize))
            (if (< i (length s)) (begin (set! d i (+ (* (ref s i) 3u64) 9u64)) (recur (+ i 1))) ())))
    "#);
    assert!(wasm.windows(3).any(|w| w == [0xfd, 0xcb, 1]), "expected i64x2.shl");
    engine_check_bytes(&wasm, r#"
        const all = f.make(40n), word = x => BigInt.asIntN(64, x);
        const view = (i, n) => f.window(all, BigInt(i), BigInt(i + n));
        for (const op of [f.forward, f.backward, f.affine]) {
            for (const [dst, src] of [[3, 3], [2, 3], [3, 2], [5, 3], [1, 3], [20, 2]]) {
                for (const n of [0, 1, 2, 3, 4, 5, 16, 17]) {
                    const data = Array.from({length: 40}, (_, i) => BigInt(i) * 0x4000000000000007n);
                    data.forEach((v, i) => f.put(all, BigInt(i), v));
                    if (op === f.affine) op(view(dst, n), view(src, n));
                    else op(view(dst, n), view(src, n), 31n, -7n);
                    for (let j = 0; j < n; ++j) {
                        const i = op === f.backward ? n - j - 1 : j, v = data[src + i];
                        data[dst + i] = op === f.affine ? 3n * v + 9n : ((v + 31n) << 3n) ^ -7n;
                    }
                    data.forEach((v, i) => assert.equal(f.get(all, BigInt(i)), word(v)));
                }
            }
            const short = f.make(7n), source = f.make(8n);
            raises(() => op(short, source, 31n, -7n));
            for (let i = 0n; i < 7n; ++i) {
                assert.equal(f.get(short, i), op === f.backward ? 0n : op === f.affine ? 9n : (31n << 3n) ^ -7n);
            }
        }
    "#);
}

#[test]
fn wasm_packets_compare_and_wrap_at_element_width() {
    for (ty, bits, signed) in [
        ("I8", 8, true), ("U8", 8, false), ("I16", 16, true), ("U16", 16, false),
        ("I32", 32, true), ("U32", 32, false), ("I64", 64, true),
    ] {
        let suffix = ty.to_lowercase();
        let wasm = compile_source(&format!(r#"
            (export make put mix product flags)
            (defn make ((n USize)) (Slice {ty}) (buffer->slice (make-buffer n 0{suffix})))
            (defn put ((x (Slice {ty})) (i USize) (v {ty})) Unit (set! x i v))
            (defn mix ((x (Slice {ty})) (seed {ty}) (k {ty}) (limit {ty})) {ty}
              (loop ((i 0usize) (a seed))
                (if (< i (length x))
                    (let ((v (ref x i)))
                      (recur (+ i 1) (bit-xor a (if (> v limit) (* v k) (- k v))))) a)))
            (defn flags ((x (Slice {ty})) (key {ty})) {ty}
              (loop ((i 0usize) (a 0{suffix}))
                (if (< i (length x))
                    (let ((v (ref x i)))
                      (recur (+ i 1) (bit-or a (if (= v key) (shr v 3u32) 0{suffix})))) a)))
            (defn product ((x (Slice {ty})) (seed {ty})) {ty}
              (loop ((i 0usize) (a seed))
                (if (< i (length x))
                    (recur (+ i 1) (* a (bit-or (shl (ref x i) 1u32) 1{suffix}))) a)))
        "#));
        assert!(wasm.windows(2).any(|w| w == [0xfd, 0x52]), "expected v128.bitselect for {ty}");
        engine_check_bytes(&wasm, &format!(r#"
            const bits = {bits}, signed = {signed};
            const narrow = v => (signed ? BigInt.asIntN : BigInt.asUintN)(bits, v);
            const host = v => bits === 64 ? BigInt.asIntN(64, v) : Number(BigInt.asIntN(32, narrow(v)));
            const limit = narrow(-91n), k = narrow(167n);
            for (let n = 0; n <= 35; n++) {{
                const x = f.make(BigInt(n));
                let a = narrow(-19n), p = narrow(31n);
                for (let i = 0; i < n; i++) {{
                    const v = narrow(0x92233648773102abn * BigInt(i) - 91n);
                    f.put(x, BigInt(i), host(v));
                    a = narrow(a ^ (v > limit ? v * k : k - v));
                    p = narrow(p * ((v << 1n) | 1n));
                }}
                assert.equal(f.flags(x, host(limit)), host(n === 0 ? 0n : limit >> 3n));
                assert.equal(f.mix(x, host(-19n), host(k), host(limit)), host(a));
                assert.equal(f.product(x, host(31n)), host(p));
            }}
        "#));
    }
}

#[test]
fn wasm_packets_round_each_float_operation_and_keep_special_values() {
    for (ty, zero, opcode) in [("F32", "0.0f32", 0xe7), ("F64", "0.0", 0xf3)] {
        let wasm = compile_source(&format!(r#"
            (export make put get transform)
            (defn make ((n USize)) (Slice {ty}) (buffer->slice (make-buffer n {zero})))
            (defn put ((x (Slice {ty})) (i USize) (v {ty})) Unit (set! x i v))
            (defn get ((x (Slice {ty})) (i USize)) {ty} (ref x i))
            (defn transform ((x (Slice {ty})) (a {ty}) (b {ty}) (d {ty})) Unit
              (loop ((i 0usize))
                (if (< i (length x))
                    (begin (set! x i (f/ (f+ (f* (ref x i) a) b) d)) (recur (+ i 1))) ())))
        "#));
        assert!(wasm.windows(3).any(|w| w == [0xfd, opcode, 1]), "expected packed {ty} division");
        engine_check_bytes(&wasm, &format!(r#"
            const round = '{ty}' === 'F32' ? Math.fround : x => x;
            const epsilon = 2 ** ('{ty}' === 'F32' ? -13 : -27);
            const values = [1 - epsilon, -0, Infinity, NaN, 0, -Infinity, 1.5, -2.25, 1 - epsilon];
            for (const [a, b, d] of [[1 + epsilon, -1, 3], [1, -0, 2], [1, -0, 0]]) {{
                for (let n = 0; n <= values.length; n++) {{
                    const x = f.make(BigInt(n));
                    for (let i = 0; i < n; ++i) f.put(x, BigInt(i), values[i]);
                    f.transform(x, a, b, d);
                    for (let i = 0; i < n; ++i) {{
                        const expected = round(round(round(values[i] * a) + b) / d);
                        assert.equal(f.get(x, BigInt(i)), expected);
                    }}
                }}
            }}
        "#));
    }
}

#[test]
fn wasm_string_scans_keep_unsigned_utf8_lanes_and_relative_offsets() {
    let source = r#"
        (defn sum-text ((s String)) USize
          (let ((bytes (string->bytes s)))
            (loop ((i 0usize) (acc 18446744073709551610usize))
              (if (< i (buffer-length bytes))
                  (recur (+ i 1usize) (+ acc (as-usize (buffer-ref bytes i)))) acc))))
        (defn occurrences ((s String) (key U8)) USize
          (loop ((i 0usize) (n 7usize))
            (if (< i (string-byte-len s))
                (recur (+ i 1usize) (+ n (if (= key (string-byte-at s i)) 1usize 0usize))) n)))
        (defn find-in-text ((s String) (key U8)) USize
          (let ((n (string-byte-len s)))
            (loop ((i 0usize)) (if (< i n) (if (= key (string-byte-at s i)) i (recur (+ i 1usize))) n))))
        (defn main () Bool
          (let ((s "λ0123456789abcdefλ!"))
            (and (= (sum-text s) 1935usize)
                 (= (sum-text "") 18446744073709551610usize)
                 (= (occurrences s 187u8) 9usize) (= (occurrences s 0u8) 7usize)
                 (= (find-in-text s 187u8) 1usize) (= (find-in-text s 33u8) 20usize)
                 (= (find-in-text s 0u8) 21usize) (= (find-in-text "" 0u8) 0usize))))
    "#;
    for optimized in [false, true] {
        engine_check_bytes(&compile_source_at(source, optimized), "assert.equal(f.main(), 1);");
    }
}

#[test]
fn wasm_v128_simd_sum_u64_and_byte_count_match_scalar_across_lengths() {
    let source = r#"
        (defn sum-u64 ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 0u64))
              (if (< i n)
                  (recur (+ i 1usize) (+ acc (ref xs i)))
                  acc))))

        (defn sum-affine ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 17u64))
              (if (< i n)
                  (recur (+ i 1usize) (+ acc (+ (* (ref xs i) 3u64) 5u64)))
                  acc))))

        (defn sum-clipped ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 0u64))
              (if (< i n)
                  (let* ((v (+ (* (ref xs i) 3u64) 18446744073709551606u64))
                         (c (if (< (as-i64 v) 0) 0u64 v)))
                    (recur (+ i 1usize) (+ acc c)))
                  acc))))

        (defn count-byte-const ((xs (ReadSlice U8))) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (cnt 0u64))
              (if (< i n)
                  (recur (+ i 1usize) (+ cnt (if (= (ref xs i) 42u8) 1u64 0u64)))
                  cnt))))

        (defn count-byte-rt ((xs (ReadSlice U8)) (needle U8)) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (cnt 0u64))
              (if (< i n)
                  (recur (+ i 1usize) (+ cnt (if (= (ref xs i) needle) 1u64 0u64)))
                  cnt))))

        (defn check-u64 ((n USize)) Bool
          (let ((buf (make-buffer n 0u64)))
            (loop ((i 0usize))
              (if (< i n)
                  (begin
                    (buffer-set! buf i (+ (* (as-u64 i) 7u64) 1u64))
                    (recur (+ i 1usize)))
                  ()))
            (let* ((rs (buffer->read-slice buf))
                   (got-sum (sum-u64 rs))
                   (got-aff (sum-affine rs))
                   (got-clip (sum-clipped rs))
                   (exp-sum (loop ((i 0usize) (a 0u64))
                              (if (< i n)
                                  (recur (+ i 1usize) (+ a (+ (* (as-u64 i) 7u64) 1u64)))
                                  a)))
                   (exp-aff (loop ((i 0usize) (a 17u64))
                              (if (< i n)
                                  (recur (+ i 1usize) (+ a (+ (* (+ (* (as-u64 i) 7u64) 1u64) 3u64) 5u64)))
                                  a)))
                   (exp-clip (loop ((i 0usize) (a 0u64))
                               (if (< i n)
                                   (let* ((x (+ (* (as-u64 i) 7u64) 1u64))
                                          (v (+ (* x 3u64) 18446744073709551606u64))
                                          (c (if (< (as-i64 v) 0) 0u64 v)))
                                     (recur (+ i 1usize) (+ a c)))
                                   a))))
              (and (= got-sum exp-sum)
                   (= got-aff exp-aff)
                   (= got-clip exp-clip)))))

        (defn check-bytes ((n USize) (needle U8)) Bool
          (let ((buf (make-buffer n 0u8)))
            (loop ((i 0usize))
              (if (< i n)
                  (begin
                    (buffer-set! buf i (if (= (rem i 5usize) 0usize) 42u8 (as-u8 (rem i 7usize))))
                    (recur (+ i 1usize)))
                  ()))
            (let* ((rs (buffer->read-slice buf))
                   (got-c (count-byte-const rs))
                   (got-r (count-byte-rt rs needle))
                   (exp-c (loop ((i 0usize) (c 0u64))
                            (if (< i n)
                                (recur (+ i 1usize) (+ c (if (= (rem i 5usize) 0usize) 1u64 0u64)))
                                c)))
                   (exp-r (loop ((i 0usize) (c 0u64))
                            (if (< i n)
                                (let ((b (if (= (rem i 5usize) 0usize) 42u8 (as-u8 (rem i 7usize)))))
                                  (recur (+ i 1usize) (+ c (if (= b needle) 1u64 0u64))))
                                c))))
              (and (= got-c exp-c) (= got-r exp-r)))))

        (defn main () Bool
          (and (check-u64 0usize)
               (check-u64 1usize)
               (check-u64 2usize)
               (check-u64 3usize)
               (check-u64 15usize)
               (check-u64 16usize)
               (check-u64 33usize)
               (check-bytes 0usize 42u8)
               (check-bytes 1usize 42u8)
               (check-bytes 15usize 42u8)
               (check-bytes 16usize 42u8)
               (check-bytes 17usize 42u8)
               (check-bytes 31usize 3u8)
               (check-bytes 32usize 3u8)
               (check-bytes 33usize 3u8)
               (check-bytes 65usize 42u8)))
    "#;
    let wasm = compile_source_at(source, true);
    // Confirm v128 SIMD prefix (0xFD) instructions were actually emitted into the WasmGC module.
    assert!(
        wasm.windows(2).any(|w| w[0] == 0xFD),
        "expected WasmGC v128 SIMD (0xFD) opcodes in optimized module"
    );
    engine_check_bytes(&wasm, "assert.equal(f.main(), 1);");
}
