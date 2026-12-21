#![cfg(any(all(target_arch = "x86_64", windows), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]

#[cfg(target_arch = "x86_64")]
use flisp_codegen::{CompiledX86_64, runtime_abi::RuntimeHelper};
use flisp_codegen::{ConstPoolBase, GcShadowFrame, JitModule, RestorePlan, RuntimeSymbols, SavedRegs};
use flisp_gc::{BuiltInDescs, Heap, HeapConfig, HeapRef, heap::SimpleRoots, nursery::AllocationWindow};
use flisp_common::{EffectSet, OriginId};
use flisp_ir::{
    BasicBlock, BindingId, BlockId, EntryConvention, FuncId, InstOp, IntWidth, Intrinsic,
    NativeTypeTags, SsaFunction, SsaInst, SsaModule, Terminator, Type, ValueId,
};
use std::cell::{Cell, RefCell};

fn binary_module(name: &str, lhs: Type, rhs: Type, insts: Vec<SsaInst>) -> SsaModule {
    let last = insts.last().unwrap();
    let result = last.result;
    SsaModule {
        name: "hosted-image".into(),
        descriptors: vec![],
        functions: vec![SsaFunction {
            id: FuncId(0),
            binding_id: BindingId(0),
            name: name.into(),
            params: vec![(ValueId(0), lhs), (ValueId(1), rhs)],
            param_names: vec!["lhs".into(), "rhs".into()],
            ret_ty: last.ty.clone(),
            effects: insts.iter().fold(EffectSet::PURE, |effects, inst| effects.union(inst.effect)),
            entry_conv: EntryConvention::TypedNative,
            blocks: vec![BasicBlock {
                id: BlockId(0),
                params: vec![],
                insts,
                term: Terminator::Return(result),
            }],
            next_value: result.0 + 1,
            is_exported: false,
            is_closure_fn: false,
            optional_payload_params: vec![],
            vectorizable_loops: vec![],
            vector_idioms: vec![],
        }],
        entry_func: Some(FuncId(0)),
        init_func: None,
    }
}

#[cfg(target_arch = "x86_64")]
fn compile_image() -> CompiledX86_64 {
    let int = Type::Int(IntWidth::I64);
    let module = binary_module("sum", int.clone(), int.clone(), vec![SsaInst {
        result: ValueId(2),
        ty: int,
        op: InstOp::Intrinsic { op: Intrinsic::CheckedMul, args: vec![ValueId(0), ValueId(1)] },
        effect: EffectSet::PURE,
        origin: OriginId::DUMMY,
    }]);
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

#[cfg(target_arch = "x86_64")]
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

#[cfg(target_arch = "x86_64")]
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

#[cfg(target_arch = "x86_64")]
#[test]
fn hosted_image_rejects_malformed_runtime_fixups() {
    let image = compile_image();
    let syms = runtime_symbols(sum);
    let rejected = |image, syms: &RuntimeSymbols, expected: &str| {
        let error = JitModule::from_runtime_image(image, syms).err().expect("installed a malformed image");
        assert!(error.contains(expected), "{error}");
    };

    let mut resolved_cpu = image.clone();
    resolved_cpu.code[0] = 1;
    rejected(resolved_cpu, &syms, "CPU feature slot");
    let mut missing_cpu = image.clone();
    missing_cpu.trampolines.longjmp_or_restore = 0;
    rejected(missing_cpu, &syms, "CPU feature slot");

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

thread_local! {
    static HEAP: RefCell<Heap> = RefCell::new(Heap::new(HeapConfig {
        nursery_bytes: 32 * 1024, poison_freed: true, ..HeapConfig::default()
    }));
    static FRAME: Cell<*mut GcShadowFrame> = const { Cell::new(std::ptr::null_mut()) };
    static SITES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static INITIAL_CLOCKS: Cell<[u8; 256]> = const { Cell::new([0; 256]) };
    static BARRIER: Cell<Option<(usize, usize, usize)>> = const { Cell::new(None) };
}

unsafe extern "C" fn push(frame: *mut GcShadowFrame) -> *mut AllocationWindow {
    if !frame.is_null() {
        unsafe { (*frame).prev = FRAME.replace(frame) };
    }
    HEAP.with_borrow_mut(Heap::allocation_window)
}

unsafe extern "C" fn pop() {
    FRAME.set(unsafe { (*FRAME.get()).prev });
}

unsafe fn construct(tag: Option<u64>, n: u64, bitmap: *const u64, fields: *mut u64, site: u64) -> u64 {
    let mut roots = SimpleRoots::default();
    let mut frame = FRAME.get();
    while !frame.is_null() {
        unsafe {
            for i in 0..(*frame).count as usize {
                if *(*frame).live.add(i / 64) & (1 << (i % 64)) != 0 {
                    roots.refs.push(&mut *frame.add(1).cast::<HeapRef>().add(i));
                }
            }
            frame = (*frame).prev;
        }
    }
    let fields = unsafe { std::slice::from_raw_parts_mut(fields, n as usize) };
    let bitmap = unsafe { std::slice::from_raw_parts(bitmap, flisp_ir::native_bitmap_words(n as usize)) };
    let desc = if tag.is_some() { BuiltInDescs::NATIVE_SUM } else { BuiltInDescs::NATIVE_RECORD };
    let key = (site >> 32) as u32;
    HEAP.with_borrow_mut(|heap| {
        SITES.with_borrow_mut(|keys| {
            if keys.is_empty() {
                INITIAL_CLOCKS.set(unsafe { (*heap.allocation_window()).countdown });
            }
            keys.push(key);
        });
        heap.flush_allocations();
        heap.alloc_native_words(desc, tag.as_slice(), fields, bitmap, OriginId(site as u32), key, &mut roots).0 as u64
    })
}

unsafe extern "C" fn record(n: u64, bitmap: *const u64, fields: *mut u64, site: u64) -> u64 {
    unsafe { construct(None, n, bitmap, fields, site) }
}

unsafe extern "C" fn variant(tag: u64, n: u64, bitmap: *const u64, fields: *mut u64, site: u64) -> u64 {
    unsafe { construct(Some(tag), n, bitmap, fields, site) }
}

extern "C" fn write_barrier(owner: usize, value: usize, slot: usize) {
    BARRIER.set(Some((owner, value, slot)));
    HEAP.with_borrow_mut(|heap| heap.write_barrier_at(HeapRef(owner), HeapRef(value), slot));
}

fn install(module: &SsaModule) -> JitModule {
    let symbols = RuntimeSymbols {
        rt_shadow_push: push as *const () as usize,
        rt_shadow_pop: pop as *const () as usize,
        rt_alloc_record: record as *const () as usize,
        rt_alloc_sum: variant as *const () as usize,
        rt_write_barrier: write_barrier as *const () as usize,
        ..runtime_symbols(sum)
    };
    JitModule::compile_with_runtime(module, symbols, ConstPoolBase::default(), &mut NativeTypeTags::default(), Default::default()).unwrap()
}

#[test]
fn adjacent_tiny_buffers_fit_exactly_and_do_not_clear_the_next_object() {
    let buffer = |result, arg| SsaInst {
        result: ValueId(result), ty: Type::Buffer(Box::new(Type::Int(IntWidth::U8))),
        op: InstOp::Intrinsic { op: Intrinsic::BufNewZeroed, args: vec![ValueId(arg)] },
        effect: EffectSet::ALLOC, origin: OriginId::DUMMY,
    };
    let size = Type::Int(IntWidth::USize);
    let jit = install(&binary_module("bytes", size.clone(), size, vec![buffer(2, 0), buffer(3, 1)]));
    for len in 0..=16usize {
        let (window, start, limit) = HEAP.with_borrow_mut(|heap| {
            let ptr = heap.allocation_window();
            unsafe { (ptr, (*ptr).cursor, (*ptr).limit) }
        });
        let size = 16 + len.next_multiple_of(8);
        let end = start + 2 * size;
        assert!(end + 8 <= limit);
        unsafe {
            std::ptr::write_bytes(start as *mut u8, 0xa5, end - start + 8);
            (*window).limit = end;
        }
        let result = unsafe { jit.call_2_u64("bytes", len as u64, len as u64) }.unwrap();
        assert_eq!(result as usize, start + size);
        unsafe {
            assert_eq!((*window).cursor, end);
            (*window).limit = limit;
            for obj in [HeapRef(start), HeapRef(start + size)] {
                assert_eq!(flisp_gc::header_desc_id(obj.read_header()), BuiltInDescs::BUF_U8);
                assert_eq!(obj.read_var_len(), len);
                assert!(std::slice::from_raw_parts(obj.var_data_ptr(), len).iter().all(|&b| b == 0));
            }
            assert_eq!(*(end as *const u64), 0xa5a5_a5a5_a5a5_a5a5);
        }
    }
    HEAP.with_borrow_mut(|heap| {
        heap.flush_allocations();
        assert_eq!(heap.stats.type_stats(BuiltInDescs::BUF_U8), (34, 2 * (16 + 8 * 24 + 8 * 32)));
    });
}

#[test]
fn filled_buffers_fit_exactly_and_keep_the_header_separate_from_partial_vectors() {
    let seed = 0xabc1_2345_6789_def0u64;
    for (elem, desc, stride) in [
        (Type::Int(IntWidth::U8), BuiltInDescs::BUF_U8, 1usize),
        (Type::Int(IntWidth::I16), BuiltInDescs::BUF_PACKED16, 2),
        (Type::Int(IntWidth::U32), BuiltInDescs::BUF_PACKED32, 4),
        (Type::Int(IntWidth::I64), BuiltInDescs::BUF_I64, 8),
        (Type::Int(IntWidth::U64), BuiltInDescs::BUF_U64, 8),
        (Type::Float(flisp_ir::FloatWidth::F64), BuiltInDescs::BUF_F64, 8),
    ] {
        let alloc = SsaInst {
            result: ValueId(2), ty: Type::Buffer(Box::new(elem.clone())),
            op: InstOp::Intrinsic { op: Intrinsic::BufNew, args: vec![ValueId(0), ValueId(1)] },
            effect: EffectSet::ALLOC, origin: OriginId::DUMMY,
        };
        let jit = install(&binary_module("packed", Type::Int(IntWidth::USize), elem, vec![alloc]));
        HEAP.set(Heap::new(HeapConfig { nursery_bytes: 64 * 1024, ..HeapConfig::default() }));
        let window = HEAP.with_borrow_mut(Heap::allocation_window);
        let base = unsafe { (*window).cursor };
        let limit = unsafe { (*window).limit };
        for len in 0..=256 / stride {
            let start = unsafe { (*window).cursor };
            let size = 16 + (len * stride).next_multiple_of(8);
            let end = start + size;
            assert!(end + 8 <= limit);
            unsafe {
                (start as *mut u8).write_bytes(0xa5, size + 8);
                (*window).limit = end;
            }
            let obj = unsafe { jit.call_2_u64("packed", len as u64, seed) }.unwrap();
            assert_eq!(obj as usize, start);
            let obj = HeapRef(start);
            unsafe {
                assert_eq!((*window).cursor, end);
                (*window).limit = limit;
                assert_eq!(flisp_gc::header_desc_id(obj.read_header()), desc);
                assert_eq!(obj.read_var_len(), len);
                let data = std::slice::from_raw_parts(obj.var_data_ptr(), len * stride);
                assert!(data.chunks_exact(stride).all(|lane| lane == &seed.to_ne_bytes()[..stride]));
                assert_eq!(*(end as *const u64), 0xa5a5_a5a5_a5a5_a5a5);
            }
            HEAP.with_borrow_mut(|heap| {
                heap.flush_allocations();
                assert_eq!(heap.stats.type_stats(desc), ((len + 1) as u64, (end - base) as u64));
            });
        }
    }
}

#[test]
fn grouped_reservation_preserves_clocks_and_reloads_moved_aliases() {
    let id = flisp_ir::TypeId(0);
    let aggregate = |result, op| SsaInst {
        result: ValueId(result), ty: Type::Named { def: id, args: vec![] },
        op, effect: EffectSet::ALLOC, origin: OriginId::DUMMY,
    };
    let pair = |fields| InstOp::AllocRecord { type_id: id, desc_id: BuiltInDescs::NATIVE_RECORD, fields };
    let word = Type::Int(IntWidth::U64);
    let jit = install(&binary_module("group", word.clone(), word, vec![
        aggregate(2, pair(vec![ValueId(0), ValueId(1)])),
        aggregate(3, InstOp::AllocSum {
            type_id: id, desc_id: BuiltInDescs::NATIVE_SUM, tag: 7, fields: vec![ValueId(2), ValueId(0)],
        }),
        aggregate(4, pair(vec![ValueId(3), ValueId(2), ValueId(1)])),
    ]));
    let run = || {
        let result = unsafe { jit.call_2_u64("group", 47, 91) }.unwrap();
        assert!(FRAME.get().is_null());
        HEAP.with_borrow_mut(|heap| {
            let (outer, mask) = unsafe { heap.native_fields(HeapRef(result as usize)) };
            assert_eq!(&*mask, &[3]);
            assert_eq!(outer[2], 91);
            let inner = HeapRef(outer[0] as usize);
            assert_eq!(unsafe { *inner.payload_ptr().cast::<u64>() }, 7);
            let (variant, mask) = unsafe { heap.native_fields(inner) };
            assert_eq!(&*mask, &[1]);
            assert_eq!(variant, &[outer[1], 47]);
            let (pair, mask) = unsafe { heap.native_fields(HeapRef(outer[1] as usize)) };
            assert_eq!(&*mask, &[0]);
            assert_eq!(pair, &[47, 91]);
            heap.flush_allocations();
        });
        SITES.take()
    };
    let (initial_count, initial_bytes) = HEAP.with_borrow_mut(|heap| {
        heap.config.stress_gc = true;
        (heap.stats.total_allocs, heap.stats.total_alloc_bytes)
    });
    let keys = run();
    assert_eq!(keys.len(), 3);
    assert!(keys.iter().all(|&key| key != 0));
    let window = HEAP.with_borrow_mut(|heap| {
        heap.config.stress_gc = false;
        heap.allocation_window()
    });
    let mut expected = [9; 256];
    unsafe { (*window).countdown = expected };
    for &key in &keys {
        expected[key as u8 as usize] -= 1;
    }
    assert!(run().is_empty());
    assert_eq!(unsafe { (*window).countdown }, expected);
    for due in [0, 1] {
        let mut before = [9; 256];
        before[keys[2] as u8 as usize] = due;
        unsafe { (*window).countdown = before };
        assert_eq!(run(), keys);
        assert_eq!(INITIAL_CLOCKS.get(), before);
    }
    HEAP.with_borrow(|heap| {
        assert_eq!(heap.stats.total_allocs - initial_count, 12);
        assert_eq!(heap.stats.total_alloc_bytes - initial_bytes, 4 * (24 + 32 + 32));
    });
}

#[test]
fn cached_reference_stores_follow_backing_cards_and_expire_on_collection() {
    let id = flisp_ir::TypeId(0);
    let row = Type::Named { def: id, args: vec![] };
    let index = Type::Int(IntWidth::USize);
    let slice_ty = Type::Slice(Box::new(row.clone()));
    let node = |result, field| SsaInst {
        result: ValueId(result), ty: row.clone(), effect: EffectSet::ALLOC, origin: OriginId::DUMMY,
        op: InstOp::AllocRecord { type_id: id, desc_id: BuiltInDescs::NATIVE_RECORD, fields: vec![ValueId(field)] },
    };
    let jit = install(&binary_module("store", slice_ty, index, vec![
        node(2, 1), node(3, 2),
        SsaInst {
            result: ValueId(4), ty: Type::Unit, effect: EffectSet::WRITE, origin: OriginId::DUMMY,
            op: InstOp::CheckedStore { slice: ValueId(0), index: ValueId(1), value: ValueId(3), elem_ty: row },
        },
    ]));
    let (owner, mut slice) = HEAP.with_borrow_mut(|heap| {
        let mut roots = SimpleRoots::default();
        let owner = heap.alloc_var(BuiltInDescs::BUF_REF, 1025, OriginId::DUMMY, &mut roots);
        let slice = heap.alloc_fixed(BuiltInDescs::NATIVE_SLICE, OriginId::DUMMY, &mut roots);
        unsafe {
            slice.payload_ptr().cast::<[usize; 5]>().write([1018, owner.var_data_ptr().add(56) as usize, owner.0, 56, 8]);
        }
        (owner, slice)
    });
    for major in [false, true] {
        for (index, barrier) in [(0, true), (8, false), (9, true), (24, false), (8, true), (1017, true)] {
            unsafe { jit.call_2_u64("store", slice.0 as u64, index) }.unwrap();
            let slot = unsafe { owner.var_data_ptr().cast::<HeapRef>().add(7 + index as usize) };
            let value = unsafe { *slot };
            assert_eq!(BARRIER.take(), barrier.then_some((owner.0, value.0, slot as usize)));
        }
        HEAP.with_borrow_mut(|heap| {
            let mut roots = SimpleRoots { refs: vec![&mut slice], anys: vec![] };
            if major { heap.collect_major(&mut roots); } else { heap.collect_minor(&mut roots); }
            for index in [0, 8, 9, 24, 1017] {
                let node = unsafe { owner.var_data_ptr().cast::<HeapRef>().add(7 + index).read() };
                let (data, _) = unsafe { heap.native_fields(node) };
                let (leaf, _) = unsafe { heap.native_fields(HeapRef(data[0] as usize)) };
                assert_eq!(leaf, &[index as u64]);
            }
        });
    }
}

#[test]
fn remembered_record_stores_resume_logging_after_promotion() {
    let record = Type::Named { def: flisp_ir::TypeId(0), args: vec![] };
    let jit = install(&binary_module("set", record, Type::String, vec![SsaInst {
        result: ValueId(2), ty: Type::Unit, effect: EffectSet::WRITE, origin: OriginId::DUMMY,
        op: InstOp::StoreField { obj: ValueId(0), offset: 0, value: ValueId(1), needs_write_barrier: true },
    }]));
    let mut owner = HEAP.with_borrow_mut(|heap| {
        heap.config.tenure_age = 0;
        heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut [0], &[1], OriginId::DUMMY, 0, &mut SimpleRoots::default())
    });
    for _ in 0..2 {
        HEAP.with_borrow_mut(|heap| heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] }));
        for (i, name) in ["first", "last"].into_iter().enumerate() {
            let target = HEAP.with_borrow_mut(|heap| heap.alloc_string(name, OriginId::DUMMY, &mut SimpleRoots::default()));
            unsafe { jit.call_2_u64("set", owner.0 as u64, target.0 as u64) }.unwrap();
            assert_eq!(BARRIER.take(), (i == 0).then_some((owner.0, target.0, 0)));
        }
    }
    HEAP.with_borrow_mut(|heap| {
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        let (fields, _) = unsafe { heap.native_fields(owner) };
        assert_eq!(heap.read_string(HeapRef(fields[0] as usize)), "last");
    });
}

#[test]
fn indexed_barrier_filters_young_owners_and_reports_actual_slice_slot() {
    let inst = |result, ty, op, effect| SsaInst {
        result: ValueId(result), ty, op, effect, origin: OriginId::DUMMY,
    };
    let jit = install(&binary_module("store", Type::Slice(Box::new(Type::String)), Type::String, vec![
        inst(2, Type::Int(IntWidth::USize), InstOp::Const(flisp_ir::SsaConst::UInt(5, IntWidth::USize)), EffectSet::PURE),
        inst(3, Type::Unit, InstOp::CheckedStore {
            slice: ValueId(0), index: ValueId(2), value: ValueId(1), elem_ty: Type::String,
        }, EffectSet::WRITE),
        inst(4, Type::String, InstOp::CheckedLoad {
            slice: ValueId(0), index: ValueId(2), elem_ty: Type::String,
        }, EffectSet::READ),
    ]));
    for len in [32, 1024] {
        let (slice, owner, value) = HEAP.with_borrow_mut(|heap| {
            let mut roots = SimpleRoots::default();
            let owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut roots);
            let slice = heap.alloc_fixed(BuiltInDescs::NATIVE_SLICE, OriginId::DUMMY, &mut roots);
            let value = heap.alloc_string("stored", OriginId::DUMMY, &mut roots);
            unsafe {
                slice.payload_ptr().cast::<[usize; 5]>().write([len - 7, owner.var_data_ptr().add(56) as usize, owner.0, 56, 8]);
            }
            (slice, owner, value)
        });
        let stored = unsafe { jit.call_2_u64("store", slice.0 as u64, value.0 as u64) }.unwrap();
        assert_eq!(stored, value.0 as u64);
        assert!(FRAME.get().is_null());
        let slot = unsafe { owner.var_data_ptr().cast::<HeapRef>().add(12) };
        assert_eq!(unsafe { *slot }, value);
        assert_eq!(BARRIER.take(), (len == 1024).then_some((owner.0, value.0, slot as usize)));
    }
}

