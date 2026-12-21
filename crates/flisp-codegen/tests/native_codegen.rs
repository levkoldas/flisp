use flisp_codegen::{
    Aarch64Codegen, CallingConv, JitModule, LinkConfig, PrivateLinker, X86_64Codegen,
    emit_llvm_ir, verify_elf64,
};
use flisp_common::{
    DiagnosticBag, Fingerprint, OriginTable, SourceMap, SymbolInterner, TargetTriple,
};
use flisp_expand::{ExpandConfig, load_and_expand_graph};
use flisp_ir::{ExportedSymbol, ImportedSymbol, Package, RelocKind, Relocation, SsaModule, StackMapEntry};
use flisp_opt::{OptConfig, lower_to_ssa, monomorphize_module, optimize_ssa_module, partial_eval_module};
use flisp_types::TypeChecker;

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn installed_machine_code_is_executable_and_not_writable() {
    let ssa = compile_to_ssa("(defn main () I64 42)");
    let jit = JitModule::compile(&ssa).unwrap();
    assert_eq!(unsafe { jit.call_0_i64("main") }, Some(42));
    let entry = jit.fn_ptr("main").unwrap();

    #[cfg(windows)]
    {
        // MEMORY_BASIC_INFORMATION on Win64, including the natural padding.
        #[repr(C)]
        struct Region {
            base: usize,
            allocation_base: usize,
            allocation_protect: u32,
            partition_id: u16,
            region_size: usize,
            state: u32,
            protect: u32,
            kind: u32,
        }
        unsafe extern "system" {
            fn VirtualQuery(address: *const u8, region: *mut Region, size: usize) -> usize;
        }
        let mut region = std::mem::MaybeUninit::uninit();
        let size = std::mem::size_of::<Region>();
        assert_eq!(unsafe { VirtualQuery(entry, region.as_mut_ptr(), size) }, size);
        assert_eq!(unsafe { region.assume_init() }.protect, 0x20); // PAGE_EXECUTE_READ
    }

    #[cfg(target_os = "linux")]
    {
        let address = entry as usize;
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let permissions = maps.lines().find_map(|line| {
            let mut fields = line.split_ascii_whitespace();
            let (start, end) = fields.next()?.split_once('-')?;
            let start = usize::from_str_radix(start, 16).ok()?;
            let end = usize::from_str_radix(end, 16).ok()?;
            (start..end).contains(&address).then(|| fields.next()).flatten()
        });
        assert_eq!(permissions, Some("r-xp"));
    }
}

fn compile_to_ssa(src: &str) -> SsaModule {
    let mut sm = SourceMap::new();
    let mut syms = SymbolInterner::new();
    let mut origins = OriginTable::new();
    let mut diags = DiagnosticBag::new();
    let stdlib = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    let expanded = load_and_expand_graph(
        "native", None, src, &[stdlib], ExpandConfig::default(), &mut sm, &mut syms, &mut origins, &mut diags,
    );
    let mut tc = TypeChecker::new();
    let mut typed = tc.check_module(&expanded.module, &syms, &mut diags).module;
    assert!(
        !diags.has_errors(),
        "{}",
        diags.render_all(&sm, Some(&origins), Some(&syms))
    );
    monomorphize_module(&mut typed, &mut syms, &mut diags);
    assert!(!diags.has_errors(), "{}", diags.render_all(&sm, Some(&origins), Some(&syms)));
    partial_eval_module(&mut typed, &mut syms, 64);
    let mut ssa = lower_to_ssa(&typed, &syms);
    optimize_ssa_module(&mut ssa, &OptConfig::default());
    ssa
}

#[test]
fn scalar_private_calls_preserve_stack_and_register_cycles_on_both_x86_targets() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let Some(python) = std::env::var_os("FLISP_UNICORN_PYTHON") else { return; };
    let script = r#"
import struct, sys
from unicorn import Uc, UC_ARCH_X86, UC_MODE_64
from unicorn.x86_const import *
for line in sys.stdin:
    target, start, expected, raw = line.split()
    base, stack, end = 0x10000, 0x30000, 0x20000
    cpu = Uc(UC_ARCH_X86, UC_MODE_64)
    cpu.mem_map(base, 0x10000)
    cpu.mem_map(stack, 0x10000)
    cpu.mem_write(base, bytes.fromhex(raw))
    sp = stack + 0xff00
    cpu.mem_write(sp - 8, struct.pack('<Q', end))
    cpu.reg_write(UC_X86_REG_RSP, sp - 8)
    preserved = [UC_X86_REG_RBX, UC_X86_REG_RBP, UC_X86_REG_R12, UC_X86_REG_R13, UC_X86_REG_R14, UC_X86_REG_R15]
    if target == 'Win64': preserved.extend([UC_X86_REG_RDI, UC_X86_REG_RSI])
    for reg in preserved: cpu.reg_write(reg, 0xdead0000 + reg)
    cpu.emu_start(base + int(start), end, count=100000)
    assert cpu.reg_read(UC_X86_REG_RIP) == end, target
    assert cpu.reg_read(UC_X86_REG_RSP) == sp, target
    assert cpu.reg_read(UC_X86_REG_RAX) == int(expected), (target, cpu.reg_read(UC_X86_REG_RAX), expected)
    for reg in preserved: assert cpu.reg_read(reg) == 0xdead0000 + reg, (target, reg)
"#;
    let mut child = Command::new(python).args(["-c", script]).stdin(Stdio::piped()).spawn().unwrap();
    let mut input = std::io::BufWriter::new(child.stdin.take().unwrap());
    for n in [6, 7, 8, 9, 10, 13, 17] {
        let params = (1..=n).map(|i| format!("(p{i} I64)")).collect::<Vec<_>>().join(" ");
        let args = (1..=n).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
        let reversed = (1..=n).rev().map(|i| format!("p{i}")).collect::<Vec<_>>().join(" ");
        let sum = (1..=n).fold("0".to_string(), |s, i| format!("(+ (* p{i} {i}) {s})"));
        let ssa = compile_to_ssa(&format!(r#"
            (defn weighted ({params}) I64 {sum})
            (defn reverse ({params}) I64 (weighted {reversed}))
            (defn narrow ((x I64)) I64 (if (= x 0) (reverse {args}) (wide (- x 1) {args})))
            (defn wide ((x I64) {params}) I64 (if (= x 0) (weighted {reversed}) (narrow (- x 1))))
            (defn main () I64 (+ (narrow 50) (wide 31 {args})))
        "#));
        let expected = 2 * (1..=n).map(|i| i * (n + 1 - i)).sum::<usize>();
        for cc in [CallingConv::Win64, CallingConv::SysV] {
            let image = X86_64Codegen::new(cc).compile_module(&ssa);
            write!(input, "{cc:?} {} {expected} ", image.func_offsets["main"]).unwrap();
            for byte in image.code { write!(input, "{byte:02x}").unwrap(); }
            writeln!(input).unwrap();
        }
    }
    input.flush().unwrap();
    drop(input);
    assert!(child.wait().unwrap().success());
}

fn assert_packed_kernel(ssa: &SsaModule, jit: &JitModule, opcode: u8) {
    let baseline = X86_64Codegen::new(CallingConv::SysV).compile_module(ssa);
    assert!(baseline.code.windows(3).any(|b| b == [0x66, 0x0f, opcode]));
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let code = jit.machine_code();
        assert!(code.windows(3).any(|b| b[0] == 0xc5 && b[1] & 7 == 5 && b[2] == opcode)
            || code.windows(4).any(|b| b[0] == 0xc4 && b[1] & 31 == 1 && b[2] & 7 == 5 && b[3] == opcode)
            || code.windows(5).any(|b| b[0] == 0x62 && b[1] & 7 == 1 && b[3] & 0x60 == 0x40 && b[4] == opcode));
        assert!(code.windows(3).any(|b| b == [0xc5, 0xf8, 0x77]));
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn strided_and_nonlinear_reductions_keep_all_words_seeds_and_tails() {
    let ssa = compile_to_ssa(r#"
        (defn pair-dot ((xs (ReadSlice U64))) U64
          (loop ((i 0usize) (a 17u64))
            (if (< (+ i 1) (length xs))
                (recur (+ i 2) (+ a (* (ref xs i) (ref xs (+ i 1))))) a)))
        (defn quads ((xs (ReadSlice U64))) U64
          (loop ((i 0usize) (a 1337u64))
            (if (< (+ i 3) (length xs))
                (recur (+ i 4) (bit-xor a (+ (* (ref xs (+ i 3)) (ref xs i))
                                            (- (ref xs (+ i 1)) (ref xs (+ i 2)))))) a)))
        (defn squares ((xs (ReadSlice U64))) U64
          (loop ((i 0usize) (a 5u64))
            (if (< i (length xs))
                (let ((v (bit-xor 7u64 (ref xs i)))) (recur (+ i 1) (+ a (* v v)))) a)))
        (defn mask-all ((xs (ReadSlice U64))) U64
          (loop ((i 0usize) (a 18446744073709551613u64))
            (if (< i (length xs))
                (recur (+ i 1) (bit-and a (bit-or (ref xs i) 4294967296u64))) a)))
        (defn choose ((xs (ReadSlice I64))) I64
          (loop ((i 0usize) (a 1i64))
            (if (< i (length xs))
                (let ((v (ref xs i))) (recur (+ i 1) (+ a (if (< v 100) (- 2 v) (+ v 4))))) a)))
    "#);
    for f in &ssa.functions {
        assert!(matches!(f.vector_idioms.as_slice(), [flisp_ir::LoopVectorIdiom::VectorLoop { .. }]), "{}: {:?}", f.name, f.vector_idioms);
    }
    let jit = JitModule::compile(&ssa).unwrap();
    let data: Vec<_> = (0..284u64).map(|i| i.wrapping_mul(0x9e3779b97f4a7c15)).collect();
    for n in 0..=274 {
        let xs = &data[1..1+n];
        let pair = xs.chunks_exact(2).fold(17u64, |a,p| a.wrapping_add(p[0].wrapping_mul(p[1])));
        let quad = xs.chunks_exact(4).fold(1337, |a,q| a ^ q[3].wrapping_mul(q[0]).wrapping_add(q[1].wrapping_sub(q[2])));
        let sq = xs.iter().fold(5u64, |a,&x| a.wrapping_add((x ^ 7).wrapping_pow(2)));
        let mask = xs.iter().fold(u64::MAX-2, |a,&x| a & (x | (1<<32)));
        let choose = xs.iter().fold(1u64, |a,&x| a.wrapping_add(if (x as i64) < 100 {2u64.wrapping_sub(x)} else {x.wrapping_add(4)}));
        for (name, expected) in [("pair-dot",pair),("quads",quad),("squares",sq),("mask-all",mask),("choose",choose)] {
            assert_eq!(unsafe { jit.call_slice_u64_to_u64(name,xs) }, Some(expected), "{name} len={n}");
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn vector_streams_apply_runtime_coefficients_and_preserve_alias_order() {
    let ssa = compile_to_ssa(r#"
        (defn dot ((xs (ReadSlice U64)) (ys (ReadSlice U64))) U64
          (loop ((i 0usize) (a 19u64))
            (if (< i (length xs))
                (recur (+ i 1) (+ a (* (ref xs i) (ref ys i)))) a)))
        (defn map-two ((dst (Slice U64)) (src (ReadSlice U64)) (factor U64) (bias U64)) Unit
          (loop ((i 0usize))
            (if (< i (length src))
                (begin (set! dst i (+ (* factor (ref src i)) bias)) (recur (+ i 1))) ())))
    "#);
    for f in &ssa.functions {
        assert!(matches!(f.vector_idioms.as_slice(), [flisp_ir::LoopVectorIdiom::VectorLoop { .. }]), "{}: {:?}", f.name, f.vector_idioms);
    }
    let jit = JitModule::compile(&ssa).unwrap();
    type Dot = unsafe extern "C" fn(*const u64,usize,*const u64,usize)->u64;
    let dot: Dot = unsafe { std::mem::transmute(jit.fn_ptr("dot").unwrap()) };
    for n in 0..=99 {
        let src: Vec<_> = (0..=n as u64).map(|i| i.wrapping_mul(0xfeedabcd00000001)).collect();
        let expected = src[..n].iter().zip(&src[1..]).fold(19u64, |a,(x,y)| a.wrapping_add(x.wrapping_mul(*y)));
        assert_eq!(unsafe { dot(src[1..].as_ptr(),n,src.as_ptr(),n+1) }, expected);
        #[cfg(target_os="linux")]
        {
            type Map = unsafe extern "C" fn(*mut u64,usize,*const u64,usize,u64,u64);
            let map: Map = unsafe { std::mem::transmute(jit.fn_ptr("map-two").unwrap()) };
            for (dst, input) in [(0,0),(0,1),(1,0)] {
                let mut actual=src.clone();
                let mut checked=src.clone();
                let factor=0xfeed00000005;
                for i in 0..n { checked[dst+i]=checked[input+i].wrapping_mul(factor).wrapping_add(9); }
                let ptr=actual.as_mut_ptr();
                unsafe { map(ptr.add(dst),n,ptr.add(input),n,factor,9) };
                assert_eq!(actual,checked,"dst={dst} src={input} len={n}");
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn integer_packets_preserve_each_width_comparisons_shifts_and_runtime_seeds() {
    let ssa = compile_to_ssa(
        r#"
        (defn high ((xs (ReadSlice U8)) (seed U8)) U8
          (loop ((i 0usize) (a seed))
            (if (< i (length xs))
                (let ((v (ref xs i)))
                  (recur (+ i 1) (+ a (if (>= v 128u8) (* v v) (shl v 3u32))))) a)))
        (defn signed ((xs (ReadSlice I16)) (seed I16)) I16
          (loop ((i 0usize) (a seed))
            (if (< i (length xs))
                (let ((v (ref xs i))) (recur (+ i 1) (bit-xor a (shr v 3u32)))) a)))
        (defn product ((xs (ReadSlice U32)) (seed U32)) U32
          (loop ((i 0usize) (a seed))
            (if (< i (length xs)) (recur (+ i 1) (* a (bit-or (ref xs i) 1u32))) a)))
        (defn octets ((xs (ReadSlice U8))) U8
          (loop ((i (length xs)) (a 17u8))
            (if (> i 0usize) (let ((j (- i 1))) (recur j (* a (bit-or (ref xs j) 1u8)))) a)))
        (defn multiply ((xs (ReadSlice U64)) (seed U64)) U64
          (loop ((i 0usize) (a seed))
            (if (< i (length xs)) (recur (+ i 1) (* a (bit-or (ref xs i) 1u64))) a)))
    "#,
    );
    let jit = JitModule::compile(&ssa).unwrap();
    for f in &ssa.functions {
        assert!(
            matches!(
                f.vector_idioms.as_slice(),
                [flisp_ir::LoopVectorIdiom::VectorLoop { .. }]
            ),
            "{}: {:?}",
            f.name,
            f.vector_idioms
        );
    }
    let high: unsafe extern "C" fn(*const u8, usize, u64) -> u64 =
        unsafe { std::mem::transmute(jit.fn_ptr("high").unwrap()) };
    let signed: unsafe extern "C" fn(*const i16, usize, i64) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("signed").unwrap()) };
    let product: unsafe extern "C" fn(*const u32, usize, u64) -> u64 =
        unsafe { std::mem::transmute(jit.fn_ptr("product").unwrap()) };
    let octets: unsafe extern "C" fn(*const u8, usize) -> u64 =
        unsafe { std::mem::transmute(jit.fn_ptr("octets").unwrap()) };
    let multiply: unsafe extern "C" fn(*const u64, usize, u64) -> u64 =
        unsafe { std::mem::transmute(jit.fn_ptr("multiply").unwrap()) };
    let words: Vec<_> = (1..=196u64)
        .map(|i| i.wrapping_mul(0x9e3779b97f4a7c15))
        .collect();
    let bytes: Vec<_> = words.iter().map(|&v| v as u8).collect();
    let shorts: Vec<_> = words.iter().map(|&v| v as i16).collect();
    let ints: Vec<_> = words.iter().map(|&v| v as u32).collect();
    for n in 0..=193 {
        let x = &bytes[1..][..n];
        let a = x.iter().fold(211u8, |a, &v| {
            a.wrapping_add(if v >= 128 { v.wrapping_mul(v) } else { v << 3 })
        });
        assert_eq!(
            unsafe { high(x.as_ptr(), n, 211) },
            u64::from(a),
            "U8 len={n}"
        );
        let b = shorts[..n].iter().fold(-99i16, |a, &v| a ^ (v >> 3));
        assert_eq!(
            unsafe { signed(shorts.as_ptr(), n, -99) },
            i64::from(b),
            "I16 len={n}"
        );
        let product32 = ints[..n]
            .iter()
            .fold(0xf0000007u32, |a, &v| a.wrapping_mul(v | 1));
        assert_eq!(
            unsafe { product(ints.as_ptr(), n, 0xf0000007) },
            u64::from(product32),
            "U32 len={n}"
        );
        let product8 = x.iter().fold(17u8, |a, &v| a.wrapping_mul(v | 1));
        assert_eq!(
            unsafe { octets(x.as_ptr(), n) },
            u64::from(product8),
            "U8 product len={n}"
        );
        let product64 = words[..n].iter().fold(19u64, |a, &v| a.wrapping_mul(v | 1));
        assert_eq!(
            unsafe { multiply(words.as_ptr(), n, 19) },
            product64,
            "U64 len={n}"
        );
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn vector_region_preserves_surrounding_computation_and_scalar_live_ins() {
    let ssa = compile_to_ssa(
        r#"
        (defn combined ((xs (ReadSlice U64)) (offset U64)) U64
          (let ((sum (loop ((i 0usize) (a (+ offset 3u64)))
                       (if (< i (length xs))
                           (recur (+ i 1) (+ a (bit-xor (ref xs i) offset))) a))))
            (bit-xor (* sum 5u64) offset)))
    "#,
    );
    let f = ssa.functions.iter().find(|f| f.name == "combined").unwrap();
    assert!(
        matches!(
            f.vector_idioms.as_slice(),
            [flisp_ir::LoopVectorIdiom::LoopRegion { .. }]
        ),
        "{f:#?}"
    );
    let jit = JitModule::compile(&ssa).unwrap();
    let run: unsafe extern "C" fn(*const u64, usize, u64) -> u64 =
        unsafe { std::mem::transmute(jit.fn_ptr("combined").unwrap()) };
    let xs: Vec<_> = (0..129u64)
        .map(|i| i.wrapping_mul(0x1234567800000083))
        .collect();
    for n in 0..=xs.len() {
        for p in [0u64, 19, u64::MAX] {
            let sum = xs[..n]
                .iter()
                .fold(p.wrapping_add(3), |a, &v| a.wrapping_add(v ^ p));
            assert_eq!(
                unsafe { run(xs.as_ptr(), n, p) },
                sum.wrapping_mul(5) ^ p,
                "len={n}"
            );
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn map_packets_follow_source_order_and_strict_ieee_rounding() {
    let ssa = compile_to_ssa(
        r#"
        (defn small ((xs (Slice U8))) Unit
          (loop ((i 0usize))
            (if (< i (length xs)) (begin (set! xs i (bit-xor (shr (ref xs i) 2u32) 173u8)) (recur (+ i 1))) ())))
        (defn backward ((dst (Slice U16)) (src (ReadSlice U16))) Unit
          (loop ((i (length src)))
            (if (> i 0usize)
                (let ((j (- i 1usize))) (set! dst j (* (ref src j) 29u16)) (recur j)) ())))
        (defn scale ((xs (Slice F32))) Unit
          (loop ((i 0usize))
            (if (< i (length xs))
                (begin (set! xs i (- (* (ref xs i) 1.0000001f32) 1.0f32)) (recur (+ i 1))) ())))
        (defn div ((dst (Slice F64)) (src (ReadSlice F64))) Unit
          (loop ((i 0usize))
            (if (< i (length src))
                (begin (set! dst i (/ (fneg (ref src i)) 3.0f64)) (recur (+ i 1))) ())))
        (defn ordered ((xs (ReadSlice F64))) F64
          (loop ((i 0usize) (a 0.0f64))
            (if (< i (length xs)) (recur (+ i 1) (+ a (ref xs i))) a)))
    "#,
    );
    for f in &ssa.functions {
        if f.name == "ordered" {
            assert!(f.vector_idioms.is_empty());
        } else {
            assert!(
                matches!(
                    f.vector_idioms.as_slice(),
                    [flisp_ir::LoopVectorIdiom::VectorLoop { .. }]
                ),
                "{}: {:?}",
                f.name,
                f.vector_idioms
            );
        }
    }
    let jit = JitModule::compile(&ssa).unwrap();
    let small: unsafe extern "C" fn(*mut u8, usize) =
        unsafe { std::mem::transmute(jit.fn_ptr("small").unwrap()) };
    let backward: unsafe extern "C" fn(*mut u16, usize, *const u16, usize) =
        unsafe { std::mem::transmute(jit.fn_ptr("backward").unwrap()) };
    let scale: unsafe extern "C" fn(*mut f32, usize) =
        unsafe { std::mem::transmute(jit.fn_ptr("scale").unwrap()) };
    let div: unsafe extern "C" fn(*mut f64, usize, *const f64, usize) =
        unsafe { std::mem::transmute(jit.fn_ptr("div").unwrap()) };
    let ordered: unsafe extern "C" fn(*const f64, usize) -> u64 =
        unsafe { std::mem::transmute(jit.fn_ptr("ordered").unwrap()) };
    let cancellation = [1e20, 1.0, -1e20, 1.0, 1e20, 1.0, -1e20, 1.0];
    assert_eq!(
        f64::from_bits(unsafe { ordered(cancellation.as_ptr(), cancellation.len()) }),
        1.0
    );
    for n in 0..=130 {
        let mut xs: Vec<u8> = (0..n + 2).map(|i| (i * 71) as u8).collect();
        let mut check = xs.clone();
        for v in &mut check[1..=n] {
            *v = (*v >> 2) ^ 173;
        }
        unsafe { small(xs.as_mut_ptr().add(1), n) };
        assert_eq!(xs, check);
        for (dst, src) in [(0, 0), (1, 0), (0, 1), (n + 1, 0)] {
            let mut xs: Vec<u16> = (0..2 * n + 2).map(|i| (i * 511 + 77) as u16).collect();
            let mut check = xs.clone();
            for i in (0..n).rev() {
                check[i + dst] = check[i + src].wrapping_mul(29);
            }
            let p = xs.as_mut_ptr();
            unsafe { backward(p.add(dst), n, p.add(src), n) };
            assert_eq!(xs, check, "reverse len={n} dst={dst}");
        }
        let mut ys: Vec<f32> = [
            f32::from_bits(0x3f7ffffe),
            -1.0,
            -0.0,
            1e-36,
            f32::INFINITY,
            0.7,
        ]
        .into_iter()
        .cycle()
        .take(n + 2)
        .collect();
        let mut check = ys.clone();
        for v in &mut check[1..=n] {
            *v = *v * 1.0000001f32 - 1.0f32;
        }
        unsafe { scale(ys.as_mut_ptr().add(1), n) };
        assert!(
            ys.iter()
                .zip(check)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "float len={n}"
        );
        let src: Vec<f64> = [-0.0, 0.0, 1.5, -2.0, f64::INFINITY, f64::MIN_POSITIVE]
            .into_iter()
            .cycle()
            .take(n)
            .collect();
        for offset in 0..4 {
            let mut dst = vec![71.0; n + 4];
            unsafe { div(dst.as_mut_ptr().add(offset), n, src.as_ptr(), n) };
            for (i, x) in dst.iter().enumerate() {
                let want = if (offset..offset + n).contains(&i) {
                    -src[i - offset] / 3.0
                } else {
                    71.0
                };
                assert_eq!(
                    x.to_bits(),
                    want.to_bits(),
                    "double len={n} offset={offset}"
                );
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn byte_count_widens_before_lane_overflow_and_adds_seed_once() {
    let jit = JitModule::compile(&compile_to_ssa(r#"
        (defn count-byte ((xs (ReadSlice U8)) (needle U8)) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (cnt 18446744073709551610u64))
              (if (< i n)
                  (recur (+ i 1usize) (if (= (ref xs i) needle) (+ cnt 1u64) cnt))
                  cnt))))
    "#)).unwrap();
    let mixed: Vec<_> = (0..33_024).map(|i| (i % 5) as u8).collect();
    for start in 0..32 {
        for n in [127, 128, 129, 158, 159, 160, 255, 256, 257, 16_256, 16_287, 32_513] {
            let xs = &mixed[start..start + n];
            let expected = xs.iter().filter(|&&x| x == 3).count() as u64;
            let count = unsafe { jit.call_slice_u8_u8_to_u64("count-byte", xs, 3) };
            assert_eq!(count, Some(expected.wrapping_sub(6)), "offset={start} len={n}");
        }
    }
    let data = vec![255u8; 33_024];
    for len in (0..=257).chain(16_255..=16_385).chain([32_511, 32_512, 32_513, 32_927]) {
        let xs = &data[13..13 + len];
        for (needle, count) in [(255, len), (0, 0)] {
            let actual = unsafe { jit.call_slice_u8_u8_to_u64("count-byte", xs, needle) };
            assert_eq!(actual, Some((u64::MAX - 5).wrapping_add(count as u64)), "len={len}, byte={needle}");
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn byte_find_returns_first_match_across_alignment_and_tail_overlaps() {
    let jit = JitModule::compile(&compile_to_ssa(r#"
        (defn find-byte ((xs (ReadSlice U8)) (needle U8)) I64
          (let ((n (length xs)))
            (loop ((i 0usize))
              (if (< i n)
                  (if (= (ref xs i) needle) (as-i64 i) (recur (+ i 1usize)))
                  -7))))
        (defn find-ff ((xs (ReadSlice U8))) USize
          (let ((n (length xs)))
            (loop ((i 0usize))
              (if (< i n)
                  (if (= (ref xs i) 255u8) i (recur (+ i 1usize)))
                  n))))
    "#)).unwrap();
    let mut data = [255u8; 512];
    let check = |xs: &[u8], first: Option<usize>| {
        let runtime = unsafe { jit.call_slice_u8_u8_to_u64("find-byte", xs, 255).unwrap() };
        let constant = unsafe { jit.call_slice_u8_to_u64("find-ff", xs).unwrap() };
        assert_eq!(runtime as i64, first.map_or(-7, |i| i as i64), "len={}", xs.len());
        assert_eq!(constant as usize, first.unwrap_or(xs.len()), "len={}", xs.len());
    };
    for start in 1..=32 {
        for len in (0..=161).chain([255, 256, 257, 383, 384, 385]) {
            let xs = &mut data[start..start + len];
            xs.fill(0);
            check(xs, None);
            if let Some(last) = xs.last_mut() {
                *last = 255;
                check(xs, Some(len - 1));
            }
        }
        let xs = &mut data[start..start + 385];
        xs.fill(0);
        for i in (0..xs.len()).rev() {
            xs[i] = 255;
            check(xs, Some(i));
        }
    }
}

#[test]
fn native_x86_64_jit_executes_sum_u64_reference_kernel() {
    let src = r#"
        (defn sum-u64 ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0) (acc 0))
              (if (< i n)
                  (recur (+ i 1) (+ acc (ref xs i)))
                  acc))))
    "#;
    let ssa = compile_to_ssa(src);
    let jit = JitModule::compile(&ssa).expect("JIT compilation failed");
    let data: Vec<u64> = (1..=100_000).collect();
    let expected: u64 = data.iter().sum();
    let got = unsafe { jit.call_slice_u64_to_u64("sum-u64", &data).unwrap() };
    assert_eq!(got, expected);
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn rotated_loop_checks_the_first_trip_and_rotates_the_latch_arguments() {
    let ssa = compile_to_ssa(r#"
        (defn weighted-fibonacci ((steps I64) (initial I64)) I64
          (loop ((n steps) (a initial) (b 3))
            (if (> n 0)
                (recur (- n 1) b (+ a b))
                (- a (* 2 b)))))
    "#);
    let jit = JitModule::compile(&ssa).unwrap();
    let entry: unsafe extern "C" fn(i64, i64) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("weighted-fibonacci").unwrap()) };
    for steps in [-3, 0, 1, 2, 80] {
        let (mut a, mut b) = (i64::MAX, 3i64);
        for _ in 0..steps {
            (a, b) = (b, a.wrapping_add(b));
        }
        assert_eq!(unsafe { entry(steps, i64::MAX) }, a.wrapping_sub(b.wrapping_mul(2)), "{steps}");
    }
}

#[test]
fn affine_reduction_preserves_wrapping_and_scalar_tail() {
    let ssa = compile_to_ssa(r#"
        (defn step ((x U64)) U64 (- 17 (+ 1 (* x 4294967307u64))))
        (defn affine ((xs (ReadSlice U64))) U64
          (loop ((i 0) (acc 31337u64))
            (if (< i (length xs))
                (recur (+ i 1) (+ acc (step (ref xs i))))
                acc)))
    "#);
    let jit = JitModule::compile(&ssa).unwrap();
    let values = [0, u64::MAX, 1, 42, 77, 9, 1 << 63, 3, 45, 99, 101, 13, 2, 17, u64::MAX - 1, 256, 21];
    for len in 0..=values.len() {
        let input = &values[..len];
        let expected = input.iter().fold(31337u64, |acc, &x| {
            acc.wrapping_add(16u64.wrapping_sub(x.wrapping_mul(4294967307)))
        });
        assert_eq!(unsafe { jit.call_slice_u64_to_u64("affine", input) }, Some(expected), "len={len}");
    }
    assert_packed_kernel(&ssa, &jit, 0xd4);
}

#[test]
fn native_x86_64_jit_executes_specialized_operative_and_1m_tail_calls() {
    let src = r#"
        (def runtime-if
          (vau (test yes no) env Any
            (if (expect Bool (eval test env))
                (eval yes env)
                (eval no env))))

        (defn clamp-to-zero ((x I64)) I64
          (expect I64
            (operate runtime-if (capture-environment x)
              (< x 0) 0 x)))

        (defn tail-sum ((n I64) (acc I64)) I64
          (if (= n 0)
              acc
              (tail-sum (- n 1) (+ acc n))))
    "#;
    let ssa = compile_to_ssa(src);
    let jit = JitModule::compile(&ssa).expect("JIT failed");
    unsafe {
        assert_eq!(jit.call_1_i64("clamp-to-zero", -42), Some(0));
        assert_eq!(jit.call_1_i64("clamp-to-zero", 99), Some(99));
        // 1,000,000 native tail jumps — would instantly overflow stack if not compiled to `jmp`!
        assert_eq!(jit.call_2_i64("tail-sum", 1_000_000, 0), Some(500_000_500_000));
    }
}

#[test]
fn staged_operative_emits_identical_code_to_handwritten_branch() {
    let handwritten = "(defn clamp ((x I64)) I64 (if (< x 0) 0 x))";
    let staged = r#"
        (def branch
          (vau (p yes no) env Any
            (if (expect Bool (eval p env)) (eval yes env) (eval no env))))
        (defn clamp ((x I64)) I64
          (expect I64 (operate branch (capture-environment x) (< x 0) 0 x)))
    "#;
    let emit = |source| {
        let module = compile_to_ssa(source);
        X86_64Codegen::new(CallingConv::SysV).compile_module(&module).code
    };
    assert_eq!(emit(staged), emit(handwritten));
}

#[test]
fn staged_syntax_roundtrip_and_queries_emit_identical_code_to_handwritten_branch() {
    let handwritten = "(defn choose ((p Bool) (x I64)) I64 (if p x 0))";
    let staged = r#"
        (def branch
          (vau (p yes no) env Any
            (let* ((datum (syntax->datum p))
                   (predicate (datum->syntax p datum)))
              (if (and (identifier? predicate)
                       (free-identifier=? p predicate)
                       (bound-identifier=? p predicate))
                  (if (expect Bool (eval predicate env))
                      (eval yes env)
                      (eval (syntax->datum no) env))
                  (raise "incorrect lexical context")))))
        (defn choose ((p Bool) (x I64)) I64
          (expect I64 (operate branch (capture-environment p x) p x 0)))
    "#;
    let emit = |source| {
        X86_64Codegen::new(CallingConv::SysV).compile_module(&compile_to_ssa(source)).code
    };
    assert_eq!(emit(staged), emit(handwritten));
}

#[test]
fn fixed_shape_coordinates_emit_the_same_access_as_a_flat_constant_index() {
    let staged = r#"
        (import std::array)
        (define-fixed-array Grid grid-ref grid-set! ((+ 1 1) 3))
        (defn access ((a (Grid I64))) I64 (grid-ref a 1 2))
    "#;
    let flat = "(defn access ((a (Array I64 6))) I64 (array-ref a 5))";
    let emit = |source| {
        let mut module = compile_to_ssa(source);
        module.functions.retain(|fun| fun.name == "access");
        assert_eq!(module.functions.len(), 1);
        assert!(module.functions[0].blocks.iter().flat_map(|b| &b.insts).all(|inst| {
            !matches!(inst.op, flisp_ir::InstOp::CallDirect { .. } | flisp_ir::InstOp::CallIndirect { .. })
        }));
        X86_64Codegen::new(CallingConv::SysV).compile_module(&module).code
    };
    assert_eq!(emit(staged), emit(flat));
}

#[test]
fn elf64_and_llvm_ir_for_both_x86_64_and_aarch64_linux() {
    let src = r#"
        (record Stored (mut label String) (value Any))
        (data Choice (Left String) (Right I64 Any))
        (data MaybeLabel (Missing) (Present String))
        (defn sum-u64 ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0) (acc 0))
              (if (< i n)
                  (recur (+ i 1) (+ acc (ref xs i)))
                  acc))))
        (defn main () I64 0)
    "#;
    let ssa = compile_to_ssa(src);

    // 1. x86_64-unknown-linux-gnu ELF64 + .flpkg + PrivateLinker
    let mut cg_x64 = X86_64Codegen::new(CallingConv::SysV);
    let out_x64 = cg_x64.compile_module(&ssa);
    let mut pkg_x64 = Package {
        name: "app".into(),
        target: TargetTriple::LinuxX86_64,
        source_fingerprint: Fingerprint::ZERO,
        interface_fingerprint: Fingerprint::ZERO,
        repr_fingerprint: Fingerprint::ZERO,
        exports: vec![ExportedSymbol {
            name: "main".into(),
            type_sig: "(Fn () I64)".into(),
            type_contract: Fingerprint::hash_bytes(b"(Fn () I64)"),
            effects: flisp_common::EffectSet::PURE,
            process_entry: true,
            code_offset: *out_x64.func_offsets.get("main").unwrap() as u32,
        }],
        descriptors: ssa.descriptors.clone(),
        imports: Vec::new(),
        native_code: out_x64.code,
        relocations: vec![],
        stack_maps: out_x64.stack_maps,
        data: Default::default(),
    };
    pkg_x64.compute_fingerprints(Fingerprint::hash_bytes(src.as_bytes()));
    let encoded = pkg_x64.encode();
    let decoded = Package::decode(&encoded).expect("decode .flpkg");
    assert_eq!(decoded.descriptors, pkg_x64.descriptors);
    let mut inconsistent = pkg_x64.clone();
    let tagged = inconsistent.descriptors.iter_mut().find(|d| d.name == "Choice").unwrap();
    let Some(flisp_ir::SumEncoding::Tagged { variants, .. }) = &mut tagged.sum_encoding else {
        panic!("Choice should use a tagged representation");
    };
    variants[0].ref_offsets.clear();
    assert!(Package::decode(&inconsistent.encode()).unwrap_err().contains("layout fingerprint mismatch"));
    let mut inconsistent = pkg_x64.clone();
    inconsistent.exports[0].type_sig = "(Fn (U64) I64)".into();
    assert!(Package::decode(&inconsistent.encode()).unwrap_err().contains("interface fingerprint mismatch"));
    let mut inconsistent = pkg_x64.clone();
    inconsistent.repr_fingerprint = Fingerprint::ZERO;
    assert!(Package::decode(&inconsistent.encode()).unwrap_err().contains("representation fingerprint mismatch"));
    assert_eq!(decoded.encode(), encoded);
    let mut corrupt = encoded.clone();
    corrupt[8] ^= 1;
    assert_eq!(Package::decode(&corrupt).unwrap_err(), ".flpkg checksum mismatch");

    let mut trailing = encoded[..encoded.len() - 32].to_vec();
    trailing.push(0);
    let checksum = Fingerprint::hash_bytes(&trailing);
    trailing.extend_from_slice(&checksum.0);
    assert_eq!(Package::decode(&trailing).unwrap_err(), "unexpected trailing bytes in .flpkg");


    let linked_x64 = PrivateLinker::link(
        &[decoded.clone()],
        &LinkConfig {
            target: TargetTriple::LinuxX86_64,
            entry_symbol: "main".into(),
        },
    )
    .expect("link x86_64 ELF64");
    let info_x64 = verify_elf64(&linked_x64.bytes).expect("valid x86_64 ELF64");
    assert_eq!(info_x64.machine, 62);
    assert!(info_x64.has_flisp_meta && info_x64.has_flisp_desc && info_x64.has_flisp_roots);

    let wrong_target = PrivateLinker::link(
        &[decoded],
        &LinkConfig {
            target: TargetTriple::LinuxAarch64,
            entry_symbol: "main".into(),
        },
    ).unwrap_err();
    assert!(wrong_target.contains("target mismatch"), "{wrong_target}");

    // 2. aarch64-unknown-linux-gnu ELF64
    let mut cg_arm = Aarch64Codegen::new();
    let out_arm = cg_arm.compile_module(&ssa);
    let mut pkg_arm = Package {
        name: "app".into(),
        target: TargetTriple::LinuxAarch64,
        source_fingerprint: Fingerprint::ZERO,
        interface_fingerprint: Fingerprint::ZERO,
        repr_fingerprint: Fingerprint::ZERO,
        exports: vec![ExportedSymbol {
            name: "main".into(),
            type_sig: "(Fn () I64)".into(),
            type_contract: Fingerprint::hash_bytes(b"(Fn () I64)"),
            effects: flisp_common::EffectSet::PURE,
            process_entry: true,
            code_offset: *out_arm.func_offsets.get("main").unwrap() as u32,
        }],
        descriptors: ssa.descriptors.clone(),
        imports: Vec::new(),
        native_code: out_arm.code,
        relocations: vec![],
        stack_maps: out_arm.stack_maps,
        data: Default::default(),
    };
    pkg_arm.compute_fingerprints(Fingerprint::hash_bytes(src.as_bytes()));
    let linked_arm = PrivateLinker::link(
        &[pkg_arm],
        &LinkConfig {
            target: TargetTriple::LinuxAarch64,
            entry_symbol: "main".into(),
        },
    )
    .expect("link aarch64 ELF64");
    let info_arm = verify_elf64(&linked_arm.bytes).expect("valid aarch64 ELF64");
    assert_eq!(info_arm.machine, 183);
    assert!(info_arm.has_flisp_meta && info_arm.has_flisp_desc && info_arm.has_flisp_roots);

    // 3. LLVM IR checks for both targets
    let ll_x64 = emit_llvm_ir(&ssa, TargetTriple::LinuxX86_64);
    let ll_arm = emit_llvm_ir(&ssa, TargetTriple::LinuxAarch64);
    assert!(ll_x64.contains("x86_64-unknown-linux-gnu"));
    assert!(ll_arm.contains("aarch64-unknown-linux-gnu"));
    for listing in [&ll_arm, &ll_x64] {
        assert!(listing.contains("define fastcc i64 @main()"));
    }
    assert!(ll_x64.contains("getelementptr inbounds i64"));
    assert!(ll_x64.contains("llvm.loop.vectorize.enable"));
}

fn native_fragment(module: &str, name: &str, code: Vec<u8>, target: TargetTriple) -> Package {
    let mut pkg = Package {
        name: module.into(), target, native_code: code,
        source_fingerprint: Fingerprint::ZERO,
        interface_fingerprint: Fingerprint::ZERO,
        repr_fingerprint: Fingerprint::ZERO,
        exports: vec![ExportedSymbol {
            name: name.into(), code_offset: 0, type_sig: "(Fn () I64)".into(),
            type_contract: Fingerprint::hash_bytes(b"(Fn () I64)"),
            effects: flisp_common::EffectSet::PURE,
            process_entry: true,
        }],
        descriptors: Vec::new(), imports: Vec::new(), relocations: Vec::new(), stack_maps: Vec::new(),
        data: Default::default(),
    };
    pkg.compute_fingerprints(Fingerprint::hash_bytes(&[]));
    pkg
}

#[test]
fn linker_resolves_qualified_calls_and_rebases_addresses_and_root_maps() {
    let target = TargetTriple::LinuxX86_64;
    let mut app = native_fragment("client", "main", vec![0xe8, 0, 0, 0, 0, 0xe9, 0, 0, 0, 0], target);
    app.relocations = vec![
        Relocation { offset: 1, import: 0, kind: RelocKind::X86Rel32 },
        Relocation { offset: 6, import: 0, kind: RelocKind::X86Rel32 },
    ];
    app.stack_maps.push(StackMapEntry { pc_offset: 5, live_ref_slots: vec![-8], live_ref_regs: vec![] });
    let library = native_fragment("library", "answer", vec![0xb8, 42, 0, 0, 0, 0xc3], target);
    app.imports.push(ImportedSymbol {
        module: library.name.clone(), name: "answer".into(), signature: library.exports[0].linkage_signature(),
    });
    let other = native_fragment("other", "answer", vec![0xb8, 11, 0, 0, 0, 0xc3], target);
    let config = LinkConfig { target, entry_symbol: "client::main".into() };
    let no_library = PrivateLinker::link(&[app.clone(), other.clone()], &config).unwrap_err();
    assert!(no_library.contains("unresolved symbol `library::answer`"), "{no_library}");
    let linked = PrivateLinker::link(&[app.clone(), other.clone(), library.clone()], &config).unwrap();
    let elf = &linked.bytes;
    let word = |at: usize| u64::from_le_bytes(elf[at..at + 8].try_into().unwrap());
    let text = word(64 + 8) as usize;
    let client = text + 16;
    let answer = client + 16;
    let delta = i32::from_le_bytes(elf[client + 1..client + 5].try_into().unwrap());
    assert_eq!((client + 5) as i64 + i64::from(delta), answer as i64);
    let delta = i32::from_le_bytes(elf[client + 6..client + 10].try_into().unwrap());
    assert_eq!((client + 10) as i64 + i64::from(delta), answer as i64);
    let section_table = word(40) as usize;
    let roots = word(section_table + 3 * 64 + 24) as usize;
    assert_eq!(u32::from_le_bytes(elf[roots + 4..roots + 8].try_into().unwrap()), 21);

    let missing = LinkConfig { target, entry_symbol: "missing".into() };
    assert!(PrivateLinker::link(&[other.clone()], &missing).unwrap_err().contains("not found"));
    let ambiguous = LinkConfig { target, entry_symbol: "answer".into() };
    assert!(PrivateLinker::link(&[other.clone(), library.clone()], &ambiguous).unwrap_err().contains("ambiguous entry"));
    app.relocations[1].offset = 1;
    assert!(PrivateLinker::link(&[app.clone(), library.clone()], &config).unwrap_err().contains("overlapping"));
    app.relocations[1].offset = 6;
    app.native_code[5] = 0xc3;
    assert!(PrivateLinker::link(&[app.clone(), library.clone()], &config).unwrap_err().contains("does not refer to CALL or JMP"));
    app.native_code[5] = 0xe9;
    app.relocations[0].offset = 12; // Fits in the combined image, not in the defining fragment.
    assert!(PrivateLinker::link(&[app, library], &config).unwrap_err().contains("relocation outside code"));
}

#[test]
fn linker_patches_aarch64_calls_without_overwriting_the_opcode() {
    let target = TargetTriple::LinuxAarch64;
    let ret = 0xd65f_03c0_u32;
    let mut app = native_fragment("app", "main", [0x9400_0000u32, ret].into_iter().flat_map(u32::to_le_bytes).collect(), target);
    let library = native_fragment("lib", "answer", ret.to_le_bytes().to_vec(), target);
    app.imports.push(ImportedSymbol {
        module: library.name.clone(), name: "answer".into(), signature: library.exports[0].linkage_signature(),
    });
    app.relocations.push(Relocation { offset: 0, import: 0, kind: RelocKind::Aarch64Branch26 });
    let config = LinkConfig { target, entry_symbol: "main".into() };
    let linked = PrivateLinker::link(&[library.clone(), app.clone()], &config).unwrap();
    let text = u64::from_le_bytes(linked.bytes[72..80].try_into().unwrap()) as usize;
    let call = u32::from_le_bytes(linked.bytes[text + 16..text + 20].try_into().unwrap());
    assert_eq!(call, 0x9400_0004); // BL forward 16 bytes.
    app.relocations[0].offset = 1;
    assert!(PrivateLinker::link(&[app, library], &config).unwrap_err().contains("unaligned"));
}

#[test]
fn native_x86_64_byte_count_all_boundary_lengths_and_runtime_needle() {
    let src = r#"
        (defn count-lf ((buf (ReadSlice U8))) U64
          (let ((n (length buf)))
            (loop ((i 0) (cnt 0))
              (if (< i n)
                  (recur (+ i 1) (if (= (ref buf i) 10) (+ cnt 1) cnt))
                  cnt))))

        (defn count-byte ((buf (ReadSlice U8)) (needle U8)) U64
          (let ((n (length buf)))
            (loop ((i 0) (cnt 0))
              (if (< i n)
                  (recur (+ i 1) (if (= (ref buf i) needle) (+ cnt 1) cnt))
                  cnt))))
    "#;
    let ssa = compile_to_ssa(src);
    let jit = JitModule::compile(&ssa).expect("JIT failed");
    assert_packed_kernel(&ssa, &jit, 0xf6);

    // Test every critical boundary: 0, <16, 16, 31, 32, 33, 4064 (chunk boundary!), 4065, 10000
    for len in [0usize, 1, 7, 15, 16, 31, 32, 33, 63, 64, 4063, 4064, 4065, 8192, 10_000] {
        // Also test all-matching buffer to catch 8-bit lane saturation overflow!
        let all_lf = vec![10u8; len];
        let got_all = unsafe { jit.call_slice_u8_to_u64("count-lf", &all_lf).unwrap() };
        assert_eq!(got_all, len as u64, "all-matching len={len}");

        let mixed: Vec<u8> = (0..len)
            .map(|i| match i % 13 {
                0 => 10,
                5 => 42,
                _ => (i & 0xFF) as u8,
            })
            .collect();
        let exp_lf = mixed.iter().filter(|&&b| b == 10).count() as u64;
        let exp_42 = mixed.iter().filter(|&&b| b == 42).count() as u64;
        let got_lf = unsafe { jit.call_slice_u8_to_u64("count-lf", &mixed).unwrap() };
        let got_42 = unsafe { jit.call_slice_u8_u8_to_u64("count-byte", &mixed, 42).unwrap() };
        assert_eq!(got_lf, exp_lf, "mixed count-lf len={len}");
        assert_eq!(got_42, exp_42, "mixed count-byte(42) len={len}");
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn packed_affine_transforms_preserve_forward_and_backward_alias_order() {
    let source = r#"
        (defn forward ((dst (Slice U64)) (src (ReadSlice U64))) Unit
          (let ((n (length src)))
            (loop ((i 0))
              (if (< i n)
                  (begin (set! dst i (+ (* (ref src i) 5) 18446744073709551613u64))
                         (recur (+ i 1)))
                  ()))))
        (defn reverse ((dst (Slice U64)) (src (ReadSlice U64))) Unit
          (loop ((i (length src)))
            (if (> i 0)
                (let ((j (- i 1)))
                  (set! dst j (+ (* 0xfedcba9876543211u64 (ref src j)) 18446744073709551613u64))
                  (recur j))
                ())))
    "#;
    let ssa = compile_to_ssa(source);
    let jit = JitModule::compile(&ssa).unwrap();
    assert_packed_kernel(&ssa, &jit, 0xd4);
    let hosted_code = |frames| JitModule::compile_runtime_image(
        &ssa, Default::default(), &mut flisp_ir::NativeTypeTags::default(),
        flisp_codegen::RuntimeInstrumentation { frames, ..Default::default() },
    ).unwrap().code;
    assert_eq!(hosted_code(false), hosted_code(true), "source locations must not disable the packed loop");
    for (name, backward) in [("forward", false), ("reverse", true)] {
        let scale = if backward { 0xfedcba9876543211 } else { 5 };
        type Kernel = unsafe extern "C" fn(*mut u64, usize, *const u64, usize);
        let run: Kernel = unsafe { std::mem::transmute(jit.fn_ptr(name).unwrap()) };
        for n in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257] {
            for (src, dst) in [(0, n + 2), (n + 2, 0), (1, 1), (1, 2), (2, 1), (1, 5), (5, 1)] {
                let mut storage: Vec<_> = (0..src.max(dst) + n + 1)
                    .map(|i| u64::MAX.wrapping_sub(i as u64 * 201)).collect();
                let mut expected = storage.clone();
                for iteration in 0..n {
                    let i = if backward { n - iteration - 1 } else { iteration };
                    expected[dst + i] = expected[src + i].wrapping_mul(scale).wrapping_sub(3);
                }
                let base = storage.as_mut_ptr();
                unsafe { run(base.add(dst), n, base.add(src), n) };
                assert_eq!(storage, expected, "{name} n={n}, src={src}, dst={dst}");
            }
        }
    }
}

#[test]
fn native_x86_64_sum_u64_edge_lengths_and_nonzero_init() {
    let src = r#"
        (defn sum-plus-100 ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0) (acc 100))
              (if (< i n)
                  (recur (+ i 1) (+ acc (ref xs i)))
                  acc))))
    "#;
    let ssa = compile_to_ssa(src);
    let jit = JitModule::compile(&ssa).expect("JIT failed");
    for len in 0..=25usize {
        let data: Vec<u64> = (1..=len as u64).map(|x| x * 7).collect();
        let expected: u64 = 100 + data.iter().sum::<u64>();
        let got = unsafe { jit.call_slice_u64_to_u64("sum-plus-100", &data).unwrap() };
        assert_eq!(got, expected, "sum-plus-100 len={len}");
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn unsigned_constant_division_matches_rust_without_hardware_div() {
    use std::fmt::Write;

    let hardware_div = |b: &[u8]| matches!(b, [0x48 | 0x49, 0xf7, 0xf0..=0xf7]);
    for (ty, bits) in [("U8", 8), ("U16", 16), ("U32", 32), ("U64", 64), ("USize", 64)] {
        let max = u64::MAX >> (64 - bits);
        let high = (max >> 1) + 1;
        let divisors = [
            1, 2, 3, 5, 7, 14, 31, 63, 127, 255, 1025, 0x8000_0001, 0x1_0000_0001,
            high - 1, high, high + 1, max - 1, max,
        ];
        let divisors = divisors.into_iter().filter(|&d| d <= max).enumerate();
        let suffix = ty.to_ascii_lowercase();
        let mut src = String::new();
        for (i, d) in divisors.clone() {
            writeln!(src, "(defn q{i} ((x {ty})) {ty} (/ x {d}{suffix}))").unwrap();
            writeln!(src, "(defn r{i} ((x {ty})) {ty} (% x {d}{suffix}))").unwrap();
        }
        let jit = JitModule::compile(&compile_to_ssa(&src)).unwrap();
        let code = jit.machine_code();
        assert!(!code.windows(3).any(hardware_div), "{ty}");
        if bits == 64 {
            assert!(code.windows(3).any(|b| matches!(b, [0x48 | 0x49, 0xf7, 0xe0..=0xe7])));
        }
        for (i, d) in divisors {
            let run = |name: &str| -> unsafe extern "C" fn(u64) -> u64 {
                unsafe { std::mem::transmute(jit.fn_ptr(name).unwrap()) }
            };
            let quotient = run(&format!("q{i}"));
            let remainder = run(&format!("r{i}"));
            let last = max - max % d;
            let edges = [0, 1, d - 1, d, d.saturating_add(1), high - 1, high, high + 1, last - 1, last, max - 1, max];
            let spread = (0..=255u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) & max);
            for n in edges.into_iter().chain(spread).filter(|&n| n <= max) {
                let actual = unsafe { (quotient(n), remainder(n)) };
                assert_eq!(actual, (n / d, n % d), "{ty}: {n} / {d}");
            }
        }
    }
    let dynamic = JitModule::compile(&compile_to_ssa("(defn residue ((x U64) (d U64)) U64 (% x d))")).unwrap();
    assert!(dynamic.machine_code().windows(3).any(hardware_div));
    assert_eq!(unsafe { dynamic.call_2_u64("residue", u64::MAX, 31) }, Some(u64::MAX % 31));
    for op in ["/", "%"] {
        let zero = compile_to_ssa(&format!("(defn checked ((x U64)) U64 ({op} x 0u64))"));
        assert!(JitModule::compile(&zero).unwrap().machine_code().contains(&0xcc));
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn unsigned_constant_division_preserves_live_inputs_and_signed_fallback() {
    let jit = JitModule::compile(&compile_to_ssa(r#"
        (defn mixed ((x U64) (y U64) (z U64)) U64
          (+ (% x 31u64) (+ (/ y 3u64) (+ (% z 1025u64) (+ x (+ y z))))))
        (defn signed ((x I64)) I64 (+ (/ x -7) (% x -7)))
    "#)).unwrap();
    let mixed: unsafe extern "C" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(jit.fn_ptr("mixed").unwrap()) };
    for (x, y, z) in [(31, 9, 1024), (u64::MAX, u64::MAX - 5, 1 << 63), (0, 1, u64::MAX)] {
        let expected = (x % 31).wrapping_add(y / 3).wrapping_add(z % 1025)
            .wrapping_add(x).wrapping_add(y).wrapping_add(z);
        assert_eq!(unsafe { mixed(x, y, z) }, expected);
    }
    for n in [i64::MIN, -8, 0, 9, i64::MAX] {
        assert_eq!(unsafe { jit.call_1_i64("signed", n) }, Some(n / -7 + n % -7));
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn constant_remainder_conditions_preserve_the_full_unsigned_domain() {
    for divisor in [3, 6, 7, 30, 1025, 3 << 60, (1 << 63) + 1, u64::MAX - 1, u64::MAX] {
        for r in [0, 1, divisor / 2, divisor - 1] {
            let ssa = compile_to_ssa(&format!(r#"
                (defn eq ((x U64)) U64 (if (= (% x {divisor}u64) {r}u64) 5u64 8u64))
                (defn ne ((x U64)) Bool (!= (% x {divisor}u64) {r}u64))
            "#));
            let jit = JitModule::compile(&ssa).unwrap();
            let ne: unsafe extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(jit.fn_ptr("ne").unwrap()) };
            let last = (u64::MAX - r) / divisor * divisor + r;
            let edges = [0, r.wrapping_sub(1), r, r + 1, divisor, u64::MAX, last, last.wrapping_add(1), last.wrapping_sub(1)];
            for n in edges.into_iter().chain((0..256u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))) {
                let matches = n % divisor == r;
                assert_eq!(unsafe { jit.call_1_i64("eq", n as i64) }, Some(if matches { 5 } else { 8 }), "{n} % {divisor} == {r}");
                assert_eq!(unsafe { ne(n) }, u64::from(!matches), "{n} % {divisor} != {r}");
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn scalar_flags_preserve_operand_order_and_wrapping_values() {
    let select = compile_to_ssa(r#"
        (defn min-signed ((x I64) (y I64)) I64 (if (<= x y) x y))
        (defn max-unsigned ((x U64) (y U64)) U64 (if (> x y) x y))
        (defn byte ((x U64)) U64
          (let ((b (as-u8 x))) (as-u64 (if (< (- b 65u8) 26u8) (+ b 32u8) b))))
    "#);
    let jit = JitModule::compile(&select).unwrap();
    let code = jit.machine_code();
    assert!(code.windows(2).any(|b| matches!(b, [0x0f, 0x4e | 0x4f])));
    assert!(code.windows(2).any(|b| matches!(b, [0x0f, 0x46 | 0x47])));
    assert!(!code.windows(2).any(|b| matches!(b, [0x0f, 0x90..=0x9f])));
    for x in 0..=255u64 {
        assert_eq!(unsafe { jit.call_1_i64("byte", x as i64) }, Some((x as u8).to_ascii_lowercase() as i64));
    }
    let predicates = JitModule::compile(&compile_to_ssa(r#"
        (defn classify ((a I64) (b I64)) I64
          (if (and (< a 128) (>= b -128))
              (if (or (= a b) (> b 4294967296)) (+ a b) (- a b))
              (if (!= a 0) 0 1)))
        (defn flags ((a I64) (b I64)) I64
          (let ((p (< a b))) (+ (if p 1 0) (if p b a))))
    "#)).unwrap();
    let values = [i64::MIN, -129, -128, -1, 0, 1, 127, 128, 1 << 32, (1 << 32) + 1, i64::MAX];
    for a in values {
        for b in values {
            let expected = if a < 128 && b >= -128 {
                if a == b || b > 1 << 32 { a.wrapping_add(b) } else { a.wrapping_sub(b) }
            } else {
                i64::from(a == 0)
            };
            unsafe {
                assert_eq!(jit.call_2_i64("min-signed", a, b), Some(a.min(b)));
                assert_eq!(jit.call_2_u64("max-unsigned", a as u64, b as u64), Some((a as u64).max(b as u64)));
                assert_eq!(predicates.call_2_i64("classify", a, b), Some(expected), "{a}, {b}");
                assert_eq!(predicates.call_2_i64("flags", a, b), Some(a.max(b).wrapping_add(i64::from(a < b))));
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[test]
fn indexed_byte_stores_use_the_low_byte_and_preserve_adjacent_elements() {
    let jit = JitModule::compile(&compile_to_ssa(r#"
        (defn update ((xs (Slice U8)) (i USize) (v U8)) U8
          (set! xs i v)
          (ref xs i))
    "#)).unwrap();
    let update: unsafe extern "C" fn(*mut u8, usize, usize, u64) -> u64 =
        unsafe { std::mem::transmute(jit.fn_ptr("update").unwrap()) };
    for i in 0..9 {
        let mut bytes = [0x93; 9];
        let v = 0xf1 - i as u8;
        let mut expected = bytes;
        expected[i] = v;
        assert_eq!(unsafe { update(bytes.as_mut_ptr(), bytes.len(), i, u64::from(v)) }, u64::from(v));
        assert_eq!(bytes, expected);
    }
}

#[test]
fn native_x86_64_unsigned_cmp_3cycle_moves_call_clobber_and_div_sra() {
    let src = r#"
        (defn u64-lt ((a U64) (b U64)) U64
          (if (< a b) 1 0))

        (defn u64-div ((a U64) (b U64)) U64
          (/ a b))

        (defn i64-div ((a I64) (b I64)) I64
          (/ a b))

        (defn keep-left ((a I64) (b I64)) I64 (+ a (- a b)))
        (defn subtract-min ((x I64)) I64 (- x -2147483648))
        (defn signed-scale ((x I64)) I64 (* (+ x 128) -128))
        (defn large-scale ((x I64)) I64 (* (- x 128) 128))
        (defn wrap-byte ((a I64) (b I64)) I64 (as-i64 (+ (as-i8 a) (as-i8 b))))

        ;; 3-cycle parallel register permutation: (a, b, c) -> (b, c, a) on every iteration!
        (defn rotate3 ((n I64)) I64
          (loop ((i 0) (a 1) (b 2) (c 3))
            (if (< i n)
                (recur (+ i 1) b c a)
                (+ (* a 100) (+ (* b 10) c)))))

        ;; Recursive non-inlined function testing caller-saved preservation across CallDirect!
        (defn fib ((n I64)) I64
          (if (< n 2)
              n
              (+ (fib (- n 1)) (fib (- n 2)))))

        ;; Record allocation completely eliminated by SRA + Escape Analysis -> pure register arithmetic!
        (record Pt (x I64) (y I64))
        (defn sum-pt ((a I64) (b I64)) I64
          (let ((p (make-Pt a b)))
            (+ (Pt-x p) (Pt-y p))))
    "#;
    let ssa = compile_to_ssa(src);
    let jit = JitModule::compile(&ssa).expect("JIT failed");
    let ll = emit_llvm_ir(&ssa, TargetTriple::LinuxX86_64);
    assert!(ll.contains("icmp ult"), "expected unsigned icmp ult in LLVM IR:\n{ll}");
    assert!(ll.contains("udiv"), "expected udiv in LLVM IR:\n{ll}");
    assert!(ll.contains("sdiv"), "expected sdiv in LLVM IR:\n{ll}");

    unsafe {
        // Unsigned U64 comparison > 2^63 (would FAIL if emitted as signed `jl`!)
        assert_eq!(jit.call_2_u64("u64-lt", 1, u64::MAX), Some(1));
        assert_eq!(jit.call_2_u64("u64-lt", u64::MAX, 1), Some(0));
        assert_eq!(jit.call_2_u64("u64-div", u64::MAX, 3), Some(u64::MAX / 3));
        assert_eq!(jit.call_2_i64("i64-div", -100, 7), Some(-14));
        // The result can reuse the dying right operand's register. SUB must
        // read that operand before overwriting its location.
        assert_eq!(jit.call_2_i64("keep-left", 19, 5), Some(33));
        assert_eq!(jit.call_2_i64("keep-left", i64::MAX, -1), Some(-1));
        assert_eq!(jit.call_2_i64("wrap-byte", 126, 21), Some(-109));
        for x in [i64::MIN, 0, 19, i64::MAX] {
            assert_eq!(jit.call_1_i64("subtract-min", x), Some(x.wrapping_sub(i32::MIN as i64)));
            assert_eq!(jit.call_1_i64("signed-scale", x), Some(x.wrapping_add(128).wrapping_mul(-128)));
            assert_eq!(jit.call_1_i64("large-scale", x), Some(x.wrapping_sub(128).wrapping_mul(128)));
        }

        // 3-cycle rotation:
        // n=0 -> 123, n=1 -> 231, n=2 -> 312, n=3 -> 123, n=5 -> 312
        assert_eq!(jit.call_1_i64("rotate3", 0), Some(123));
        assert_eq!(jit.call_1_i64("rotate3", 1), Some(231));
        assert_eq!(jit.call_1_i64("rotate3", 2), Some(312));
        assert_eq!(jit.call_1_i64("rotate3", 3), Some(123));
        assert_eq!(jit.call_1_i64("rotate3", 5), Some(312));

        // Call-clobber-safe recursion!
        assert_eq!(jit.call_1_i64("fib", 10), Some(55));
        assert_eq!(jit.call_1_i64("fib", 15), Some(610));

        // SRA eliminated allocation
        assert_eq!(jit.call_2_i64("sum-pt", 19, 23), Some(42));
    }
}

#[test]
fn aarch64_neon_simd_idioms_and_encodings() {
    let src = r#"
        (defn sum-u64 ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 0u64))
              (if (< i n)
                  (recur (+ i 1usize) (+ acc (ref xs i)))
                  acc))))

        (defn sum-affine ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 10u64))
              (if (< i n)
                  (recur (+ i 1usize) (+ acc (+ (* (ref xs i) 3u64) 5u64)))
                  acc))))

        (defn sum-clipped ((xs (ReadSlice I64))) I64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 0))
              (if (< i n)
                  (let ((v (- (* (ref xs i) 7) 10)))
                    (recur (+ i 1usize) (+ acc (if (> v 0) v 0))))
                  acc))))

        (defn sum-bytes ((xs (ReadSlice U8))) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 0u64))
              (if (< i n)
                  (recur (+ i 1usize) (+ acc (as-u64 (ref xs i))))
                  acc))))

        (defn count-byte ((xs (ReadSlice U8)) (needle U8)) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (cnt 0u64))
              (if (< i n)
                  (recur (+ i 1usize) (+ cnt (if (= (ref xs i) needle) 1u64 0u64)))
                  cnt))))

        (defn transform-fwd ((dst (Slice U64)) (src (ReadSlice U64))) Unit
          (let ((n (length src)))
            (loop ((i 0usize))
              (if (< i n)
                  (begin
                    (set! dst i (+ (* (ref src i) 13u64) 7u64))
                    (recur (+ i 1usize)))
                  ()))))

        (defn transform-bwd ((dst (Slice U64)) (src (ReadSlice U64))) Unit
          (let ((n (length src)))
            (loop ((i n))
              (if (> i 0usize)
                  (let ((j (- i 1usize)))
                    (set! dst j (+ (* (ref src j) 5u64) 1u64))
                    (recur j))
                  ()))))
    "#;
    let ssa = compile_to_ssa(src);
    let mut cg = Aarch64Codegen::new();
    cg.collect_assembly_listing();
    let out = cg.compile_module(&ssa);
    let words_of = |name: &str| -> Vec<u32> {
        let start = out.func_offsets[name];
        let end = out
            .func_offsets
            .values()
            .copied()
            .filter(|&o| o > start)
            .min()
            .unwrap_or(out.code.len());
        out.code[start..end]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    // 1. U64SumReduction: must emit 128-bit LDR Q + ADD V.2D + ADDP D0, V0.2D + FMOV X0, D0
    let w_sum = words_of("sum-u64");
    assert!(w_sum.iter().any(|&w| (w & 0xFFC0_0000) == 0x3DC0_0000), "missing LDR Qt in sum-u64");
    assert!(w_sum.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4EE0_8400), "missing ADD V.2D in sum-u64");
    assert!(w_sum.contains(&0x5EF1_B800), "missing ADDP D0, V0.2D in sum-u64");
    assert!(w_sum.contains(&0x9E66_0000), "missing FMOV X0, D0 in sum-u64");

    // 2. Affine U64SumReduction
    let w_aff = words_of("sum-affine");
    assert!(w_aff.contains(&0x5EF1_B800), "missing ADDP D0, V0.2D in sum-affine");

    // 3. Clipped zero-floor signed reduction: CMGT V1.2D, V0.2D, #0 + AND V0.16B, V0.16B, V1.16B
    let w_clip = words_of("sum-clipped");
    assert!(w_clip.contains(&0x4EE0_8801), "missing CMGT V1.2D, V0.2D, #0 in sum-clipped");
    assert!(w_clip.contains(&0x4E21_1C00), "missing AND V0.16B, V0.16B, V1.16B in sum-clipped");
    assert!(w_clip.contains(&0x5EF1_B8C0), "missing ADDP D0, V6.2D in sum-clipped");

    // 4. ByteSumReduction: UADALP V.8H, V.16B + UADDLV S4, V.8H + UADDLV H4, V4.16B
    let w_bsum = words_of("sum-bytes");
    assert!(w_bsum.iter().any(|&w| (w & 0xFFFF_FC00) == 0x6E20_6800), "missing UADALP.8H in sum-bytes");
    assert!(w_bsum.iter().any(|&w| (w & 0xFFFF_FC00) == 0x6E70_3800), "missing UADDLV S, V.8H in sum-bytes");
    assert!(w_bsum.contains(&0x6E30_3884), "missing UADDLV H4, V4.16B in sum-bytes");

    // 5. ByteCountScan: DUP V5.16B, W10 + CMEQ.16B + SUB.16B + UADDLV H0, V0.16B
    let w_bcnt = words_of("count-byte");
    assert!(w_bcnt.contains(&(0x4E01_0C00 | (10 << 5) | 5)), "missing DUP V5.16B, W10 in count-byte");
    assert!(w_bcnt.contains(&0x6E25_8C42), "missing CMEQ V2.16B, V2.16B, V5.16B in count-byte");
    assert!(w_bcnt.contains(&0x6E22_8400), "missing SUB V0.16B, V0.16B, V2.16B in count-byte");
    assert!(w_bcnt.contains(&0x6E30_3800), "missing UADDLV H0, V0.16B in count-byte");

    // 6. U64AffineTransform forward (scale=13 -> XTN/SHRN/UMULL/UMLAL/SHL + STR Q0)
    let w_fwd = words_of("transform-fwd");
    assert!(w_fwd.iter().any(|&w| (w & 0xFFC0_0000) == 0x3D80_0000), "missing STR Qt in transform-fwd");
    assert!(w_fwd.contains(&(0x0EA1_2800 | 1)), "missing XTN V1.2S, V0.2D in transform-fwd");
    assert!(w_fwd.contains(&(0x0F20_8400 | 2)), "missing SHRN V2.2S, V0.2D, #32 in transform-fwd");
    assert!(w_fwd.contains(&(0x2EA0_C000 | (3 << 16) | (2 << 5))), "missing UMULL in transform-fwd");
    assert!(w_fwd.contains(&(0x2EA0_8000 | (3 << 16) | (1 << 5))), "missing UMLAL in transform-fwd");
    assert!(w_fwd.contains(&(0x4F00_5400 | ((64 + 32) << 16))), "missing SHL V0.2D, #32 in transform-fwd");

    // 7. U64AffineTransform backward (scale=5 = 2 bits -> SHL + ADD.2D + STR Q0)
    let w_bwd = words_of("transform-bwd");
    assert!(w_bwd.iter().any(|&w| (w & 0xFFC0_0000) == 0x3D80_0000), "missing STR Qt in transform-bwd");
    assert!(w_bwd.contains(&(0x4F00_5400 | ((64 + 2) << 16) | 1)), "missing SHL V1.2D, V0.2D, #2 in transform-bwd");
    assert!(out.asm_listing.contains("addp d0, v0.2d"), "expected NEON asm listing");
    assert!(out.asm_listing.contains("cmeq v2.16b, v2.16b, v5.16b"), "expected NEON cmeq asm listing");
}

#[test]
fn aarch64_fusions_madd_ldp_and_shadow_stack_root_maps() {
    // 1. MADD fusion + fused cmp/b.cc + LDP paired field load on AArch64
    let src_scalar = r#"
        (record Pair (a I64) (b I64))
        (defn mac ((a I64) (b I64) (c I64)) I64
          (+ (* a b) c))
        (defn sum-pair ((p Pair)) I64
          (+ (Pair-a p) (Pair-b p)))
        (defn sum-to ((n I64)) I64
          (loop ((i 0) (acc 0))
            (if (< i n)
                (recur (+ i 1) (+ acc i))
                acc)))
    "#;
    let ssa_scalar = compile_to_ssa(src_scalar);
    let mut cg = Aarch64Codegen::new();
    cg.collect_assembly_listing();
    let out = cg.compile_module(&ssa_scalar);
    let words_of = |name: &str| -> Vec<u32> {
        let start = out.func_offsets[name];
        let end = out
            .func_offsets
            .values()
            .copied()
            .filter(|&o| o > start)
            .min()
            .unwrap_or(out.code.len());
        out.code[start..end]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    // MADD Xd, Xn, Xm, Xa: bits [31:21] = 0b10011011000 (0x9B00_0000), bit 15 = 0, Ra != 31
    let w_mac = words_of("mac");
    assert!(
        w_mac.iter().any(|&w| (w & 0xFFE0_8000) == 0x9B00_0000 && ((w >> 10) & 0x1F) != 31),
        "expected AArch64 MADD in mac:\n{}",
        out.asm_listing
    );

    // LDP Xt1, Xt2, [Xn, #imm] (signed offset 64-bit load pair: 0xA940_0000 mask 0xFFC0_0000)
    let w_pair = words_of("sum-pair");
    assert!(
        w_pair.iter().any(|&w| (w & 0xFFC0_0000) == 0xA940_0000),
        "expected AArch64 LDP in sum-pair:\n{}",
        out.asm_listing
    );

    // Fused CMP + B.cond in sum-to loop (no CSET materialization of Bool)
    let w_loop = words_of("sum-to");
    assert!(
        w_loop.iter().any(|&w| (w & 0xFF00_0010) == 0x5400_0000),
        "expected fused B.cond in sum-to:\n{}",
        out.asm_listing
    );

    // 2. Managed AArch64 standalone ELF with live heap refs across allocating calls -> GC shadow stack + root maps
    let src_managed = r#"
        (record BoxedPair (a I64) (b I64))
        (defn make-pair ((n I64)) BoxedPair
          (if (<= n 0)
              (make-BoxedPair 10 11)
              (let ((prev (make-pair (- n 1))))
                (make-BoxedPair (+ (BoxedPair-a prev) 1) (+ (BoxedPair-b prev) 1)))))
        (defn main () I64
          (let ((p (make-pair 3)))
            (let ((q (make-pair 4)))
              (+ (BoxedPair-a p) (BoxedPair-b q)))))
    "#;
    let ssa_managed = compile_to_ssa(src_managed);
    let syms = flisp_common::SymbolInterner::new();
    let elf_out = flisp_codegen::build_standalone_linux_elf(
        &ssa_managed,
        &[],
        &syms,
        TargetTriple::LinuxAarch64,
        &ssa_managed.descriptors,
        &[],
        None,
    )
    .expect("build AArch64 standalone ELF");
    let info = verify_elf64(&elf_out.elf_bytes).expect("valid AArch64 ELF64");
    assert_eq!(info.machine, 183);
    assert!(
        info.sections.iter().any(|s| s == ".flisp.roots"),
        "expected .flisp.roots section in managed AArch64 ELF"
    );
    assert!(
        !elf_out.stack_maps.is_empty(),
        "expected non-empty GC shadow-stack root map entries for live heap ref across call on AArch64"
    );
}

#[test]
fn llvm_ir_aliasing_fcmp_fma_switch_and_unit_calls_are_sound() {
    let src = r#"
        (data Color Red Green Blue)
        (defn touch ((dst (Slice U64)) (v U64) (n I64)) Unit
          (if (<= n 0)
              (set! dst 0usize v)
              (touch dst v (- n 1))))
        (defn copy-and-math ((dst (Slice U64)) (src (ReadSlice U64)) (a F64) (b F64) (c F64) (x F32) (y F32)) Bool
          (touch dst (ref src 0usize) 0)
          (let ((f64v (fma a b c)))
            (and (< f64v 100.0) (= x y))))
        (defn color-code ((c Color)) I64
          (match c
            (Red 1)
            (Green 2)
            (Blue 3)))
    "#;
    let ssa = compile_to_ssa(src);
    let ir = emit_llvm_ir(&ssa, TargetTriple::LinuxX86_64);

    // 1. Mutable Slice MUST NOT carry `readonly` or `noalias`; ReadSlice gets `readonly` (not `noalias`).
    let sig_line = ir
        .lines()
        .find(|l| l.starts_with("define ") && l.contains("@copy$u2d$and$u2d$math("))
        .expect("copy-and-math LLVM definition");
    assert!(
        !sig_line.contains("noalias"),
        "LLVM IR must not emit unsound `noalias` on slices: {sig_line}"
    );
    assert!(
        sig_line.contains("ptr %v0_ptr, i64 %v0_len, ptr readonly %v1_ptr, i64 %v1_len"),
        "expected mutable ptr for Slice and `ptr readonly` for ReadSlice: {sig_line}"
    );

    // 2. Unit CallDirect must not bind `%v = call void`.
    assert!(
        ir.contains("call void @touch(") || ir.contains("call fastcc void @touch("),
        "expected void call without result binding:\n{ir}"
    );
    assert!(
        !ir.contains("= call void"),
        "LLVM IR must never assign a void call result:\n{ir}"
    );

    // 3. Float comparisons and FMA intrinsic.
    assert!(ir.contains("fcmp olt double"), "expected `fcmp olt double`:\n{ir}");
    assert!(ir.contains("fcmp oeq float"), "expected `fcmp oeq float`:\n{ir}");
    assert!(ir.contains("call double @llvm.fma.f64("), "expected `@llvm.fma.f64`:\n{ir}");

    // 4. Switch terminator emits LLVM `switch` with matching tag type `i32`.
    assert!(ir.contains("load i32, ptr %gep"), "expected `load i32` for LoadTag:\n{ir}");
    assert!(ir.contains("switch i32 "), "expected LLVM `switch i32` in color-code:\n{ir}");
}
